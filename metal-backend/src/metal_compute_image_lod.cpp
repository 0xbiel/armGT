#include "metal_compute_image_lod.h"
#include "metal_spirv_module.h"
#include <spirv_cross/GLSL.std.450.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace armgt {

// Cached: getenv scans the environment and some checks below run per dispatch.
static bool LivePerfEnabled() noexcept {
    static const bool enabled = std::getenv("ARMGT_TRACE_LIVE_PERF") != nullptr;
    return enabled;
}

std::optional<MetalComputeImageMipMasks> ResolveComputeImageMipMasks(
    std::span<const MetalComputeImageLod> lods, std::uint32_t descriptor_set,
    std::uint32_t descriptor_binding, bool sampled, bool writable, std::size_t mip_count,
    std::span<const std::uint32_t> flat_words,
    const MetalComputeSamplerLookup& sampler_lookup) {
    if (mip_count == 0 || (sampled && writable)) return std::nullopt;
    bool matched = false;
    MetalComputeImageMipMasks used{};
    for (const auto& access : lods) {
        if (access.descriptor_set != descriptor_set || access.descriptor_binding != descriptor_binding ||
            access.sampled != sampled) {
            continue;
        }
        matched = true;
        bool unreachable = false;
        for (const auto& condition : access.conditions) {
            // An unevaluable guard conservatively leaves the access active.
            if (condition.dword >= flat_words.size()) continue;
            const bool holds = condition.not_equal
                ? (flat_words[condition.dword] != condition.value)
                : (flat_words[condition.dword] == condition.value);
            if (!holds) {
                unreachable = true;
                break;
            }
        }
        if (unreachable) continue;

        if (access.has_sampler) {
            if (mip_count > 32 || !sampler_lookup) return std::nullopt;
            const auto* smp = sampler_lookup(access.sampler_set, access.sampler_binding);
            if (!smp) return std::nullopt;
            float lod_f = access.explicit_lod;
            if (access.from_flat_buffer) {
                if (access.level_or_dword >= flat_words.size()) return std::nullopt;
                lod_f = static_cast<float>(std::int64_t{flat_words[access.level_or_dword]} +
                                           std::int64_t{access.level_offset});
            }
            if (!std::isfinite(lod_f) || !std::isfinite(smp->lod_bias)) return std::nullopt;
            if (smp->mip_filter == MetalGuestMipFilter::None) {
                used.initialize |= 1u;
            } else {
                const int max_m = static_cast<int>(mip_count) - 1;
                const float lo_clamp = std::clamp(smp->min_lod, 0.0f, static_cast<float>(max_m));
                const float hi_clamp = std::clamp(smp->max_lod, lo_clamp, static_cast<float>(max_m));
                const float clamped = std::clamp(lod_f + smp->lod_bias, lo_clamp, hi_clamp);
                const int lo = std::clamp(static_cast<int>(std::floor(clamped)), 0, max_m);
                const int hi = std::clamp(static_cast<int>(std::ceil(clamped)), lo, max_m);
                used.initialize |= (1u << static_cast<std::uint32_t>(lo)) |
                                   (1u << static_cast<std::uint32_t>(hi));
            }
            continue;
        }

        std::int64_t base = access.level_or_dword;
        if (access.from_flat_buffer) {
            if (access.level_or_dword >= flat_words.size()) return std::nullopt;
            base = flat_words[access.level_or_dword];
        }
        const std::int64_t mip = base + std::int64_t{access.level_offset};
        if (mip < 0 || mip >= 32 || static_cast<std::size_t>(mip) >= mip_count) return std::nullopt;
        const std::uint32_t bit = 1u << static_cast<std::uint32_t>(mip);
        used.initialize |= bit;
        if (access.write) used.writeback |= bit;
    }
    if (!matched) return std::nullopt;
    if (!sampled && (!used.initialize || (writable && !used.writeback))) return std::nullopt;
    return used;
}

bool MetalComputeImageCoverage::Covers(const MetalGuestComputeDispatch& dispatch,
    std::array<std::uint32_t, 3> extent, std::span<const std::uint32_t> flat, const MetalShadGtAuxData& aux,
    const MetalComputeSsboDwordLookup& read_ssbo) const {
    if (dispatch.indirect_args_address || dispatch.workgroup_size != group_size ||
        dispatch.group_start != std::array<std::uint32_t, 3>{} ||
        dispatch.partial_workgroup_size != std::array<std::uint32_t, 3>{}) return false;
    if (bounded_loop_word && (*bounded_loop_word >= flat.size() || flat[*bounded_loop_word] > 65535u))
        return false;
    if (single_workgroup_only && dispatch.group_count != std::array<std::uint32_t, 3>{1, 1, 1}) return false;
    if (dimensions == 2 && (extent[2] != 1 || dispatch.group_count[2] != 1)) return false;
    if (z_loop_exclusive_bound && (dimensions != 3 || dispatch.group_count[2] != 1)) return false;
    for (unsigned i = 0; i < required_image_bits.size(); ++i) {
        if ((aux.valid_images[i] & required_image_bits[i]) != required_image_bits[i]) return false;
    }
    const auto eval_source = [&](const MetalComputeBoundSource& src) -> std::optional<std::uint32_t> {
        if (!src.from_ssbo) {
            if (src.dword >= flat.size()) return std::nullopt;
            return flat[src.dword];
        }
        for (unsigned i = 0; i < src.required_buffer_bits.size(); ++i) {
            if ((aux.valid_buffers[i] & src.required_buffer_bits[i]) != src.required_buffer_bits[i]) {
                return std::nullopt;
            }
        }
        if (!read_ssbo) return std::nullopt;
        return read_ssbo(src.descriptor_set, src.descriptor_binding, src.dword);
    };
    if (z_offset) {
        const auto off = eval_source(*z_offset);
        if (!off || static_cast<std::uint64_t>(*off) * z_offset->scale != 0u) return false;
    }
    const unsigned grid_axes = z_loop_exclusive_bound ? 2u : dimensions;
    for (unsigned axis = 0; axis < grid_axes; ++axis) {
        if (!extent[axis] || !texels_per_thread[axis] || !group_divisor[axis] ||
            (group_size[axis] % group_divisor[axis]) != 0 ||
            std::uint64_t{group_size[axis] / group_divisor[axis]} * texels_per_thread[axis] *
                dispatch.group_count[axis] < extent[axis]) {
            return false;
        }
        if (inclusive_bounds) {
            const auto word = (*inclusive_bounds)[axis];
            if (word >= flat.size() || flat[word] > INT32_MAX || flat[word] < extent[axis] - 1) return false;
        }
        if (exclusive_bounds) {
            const auto word = (*exclusive_bounds)[axis];
            if (word >= flat.size() || flat[word] > INT32_MAX || flat[word] < extent[axis]) return false;
        }
        if (dynamic_inclusive_bounds[axis]) {
            const auto val = eval_source(*dynamic_inclusive_bounds[axis]);
            if (!val || *val > INT32_MAX || *val < extent[axis] - 1) return false;
        }
        if (dynamic_exclusive_bounds[axis]) {
            const auto val = eval_source(*dynamic_exclusive_bounds[axis]);
            if (!val || *val > INT32_MAX || *val < extent[axis]) return false;
        }
    }
    if (z_loop_exclusive_bound) {
        const auto word = *z_loop_exclusive_bound;
        if (!extent[2] || word >= flat.size() || flat[word] > INT32_MAX || flat[word] < extent[2]) return false;
    }
    return true;
}

namespace {

bool IsInt32Type(const spirv::Module& module, spirv::Id type_id, bool require_unsigned = false) {
    const auto* type = module.Definition(type_id, SpvOpTypeInt);
    return type && type->words.size() == 4 && type->words[2] == 32 &&
           (!require_unsigned || type->words[3] == 0);
}

bool IsSignedInt32Type(const spirv::Module& module, spirv::Id type_id) {
    const auto* type = module.Definition(type_id, SpvOpTypeInt);
    return type && type->words.size() == 4 && type->words[2] == 32 && type->words[3] != 0;
}

std::optional<std::uint32_t> ConstantInt32(const spirv::Module& module, spirv::Id id) {
    const auto* def = module.definitions[id];
    if (!def || !IsInt32Type(module, def->type)) return std::nullopt;
    if (def->Op() == SpvOpConstantNull) return 0u;
    if (def->Op() == SpvOpConstant && def->words.size() == 4) return def->words[3];
    return std::nullopt;
}

spirv::Id PeelInt32PassThrough(const spirv::Module& module, spirv::Id id) {
    for (unsigned depth = 0; depth < 4; ++depth) {
        const auto* def = module.definitions[id];
        if (!def || !IsInt32Type(module, def->type)) break;
        if ((def->Op() == SpvOpCopyObject || def->Op() == SpvOpBitcast) && def->words.size() == 4) {
            const auto* inner = module.definitions[def->words[3]];
            if (inner && IsInt32Type(module, inner->type)) {
                id = def->words[3];
                continue;
            }
        }
        break;
    }
    return id;
}

bool IsMetadataOrInterfaceOp(SpvOp op) {
    switch (op) {
    case SpvOpEntryPoint:
    case SpvOpName:
    case SpvOpMemberName:
    case SpvOpDecorate:
    case SpvOpMemberDecorate: return true;
    default: return false;
    }
}

std::uint64_t BindingKey(std::uint32_t set, std::uint32_t binding) {
    return (std::uint64_t{set} << 32) | binding;
}

bool ConditionLess(const MetalComputeFlatCondition& a, const MetalComputeFlatCondition& b) {
    return std::tie(a.dword, a.value, a.not_equal) < std::tie(b.dword, b.value, b.not_equal);
}

void CanonicalizeConditions(std::vector<MetalComputeFlatCondition>& conditions) {
    std::sort(conditions.begin(), conditions.end(), ConditionLess);
    conditions.erase(std::unique(conditions.begin(), conditions.end()), conditions.end());
    constexpr std::size_t kMaxConditionsPerBlock = 16;
    if (conditions.size() > kMaxConditionsPerBlock) conditions.resize(kMaxConditionsPerBlock);
}

std::vector<MetalComputeFlatCondition> IntersectConditions(
    const std::vector<MetalComputeFlatCondition>& a, const std::vector<MetalComputeFlatCondition>& b) {
    std::vector<MetalComputeFlatCondition> out;
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            out.push_back(a[i]);
            ++i;
            ++j;
        } else if (ConditionLess(a[i], b[j])) {
            ++i;
        } else {
            ++j;
        }
    }
    return out;
}

// Prove that every invocation in the image extent executes this image store.
// Unknown branches must reach the store on both sides. Only a recognized
// bounds check or image-validity bit may eliminate a path that misses it.
template <typename ReadBound>
std::optional<MetalComputeImageCoverage> ProveImageStore(
    const spirv::Module& module, spirv::Id entry, spirv::Id group_id, std::size_t store_index,
    std::uint32_t set, std::uint32_t binding, unsigned dimensions, ReadBound read_bound,
    int* fail_reason = nullptr) {
    const auto fail = [&](int code) -> std::optional<MetalComputeImageCoverage> {
        if (fail_reason) *fail_reason = code;
        return std::nullopt;
    };
    using namespace spirv;
    MetalComputeImageCoverage proof{.descriptor_set = set, .descriptor_binding = binding, .dimensions = dimensions};
    Id local_id = 0, global_id = 0, push = 0, first_block = 0;
    for (const auto& ins : module.instructions) {
        const auto w = ins.words;
        if (ins.Op() == SpvOpDecorate && w.size() == 4 && w[2] == SpvDecorationBuiltIn) {
            if (w[3] == SpvBuiltInLocalInvocationId) {
                if (local_id) return std::nullopt;
                local_id = w[1];
            } else if (w[3] == SpvBuiltInGlobalInvocationId) {
                if (global_id) return std::nullopt;
                global_id = w[1];
            }
        }
        if (ins.Op() == SpvOpVariable && w.size() == 4 && w[3] == SpvStorageClassPushConstant) {
            if (push) return std::nullopt;
            push = ins.result;
        }
        if (ins.Op() == SpvOpExecutionMode && w.size() == 6 && w[1] == entry && w[2] == SpvExecutionModeLocalSize) {
            proof.group_size = {w[3], w[4], w[5]};
        }
        if (ins.Op() == SpvOpLabel && !first_block) first_block = ins.result;
        if (ins.Op() == SpvOpFunctionCall || ins.Op() == SpvOpExecutionModeId) return fail(1);
    }
    if (!first_block || (dimensions == 2 && proof.group_size[2] != 1)) return fail(2);
    if (!global_id && (!group_id || !local_id)) return fail(3);
    const auto& store = module.instructions[store_index];
    const auto* coord = module.Definition(store.words[2], SpvOpCompositeConstruct);
    const auto component = [&](Id value, Id variable, unsigned axis) {
        if (!variable) return false;
        value = PeelInt32PassThrough(module, value);
        const auto* part = module.Definition(value, SpvOpCompositeExtract);
        if (!part || part->words.size() != 5 || part->words[4] != axis) return false;
        const auto* load = module.Definition(part->words[3], SpvOpLoad);
        return load && load->words.size() == 4 && load->words[3] == variable;
    };
    const auto match_z_offset_term = [&](Id value) -> std::optional<MetalComputeBoundSource> {
        value = PeelInt32PassThrough(module, value);
        if (auto src = read_bound(value)) return src;
        if (const auto* mul = module.Definition(value, SpvOpIMul);
            mul && mul->words.size() == 5 && IsInt32Type(module, mul->type)) {
            for (unsigned i : {3u, 4u}) {
                if (auto src = read_bound(mul->words[i])) {
                    if (auto scale = ConstantInt32(module, mul->words[7 - i]); scale && *scale > 0) {
                        src->scale = *scale;
                        return src;
                    }
                }
            }
        }
        return std::nullopt;
    };
    std::array<Id, 3> coord_ids{};
    if (coord && coord->words.size() == 3 + dimensions) {
        for (unsigned axis = 0; axis < dimensions; ++axis) {
            const Id cid = PeelInt32PassThrough(module, coord->words[3 + axis]);
            coord_ids[axis] = coord->words[3 + axis];
            if (component(cid, global_id, axis)) continue;
            if (proof.group_size[axis] == 1 && component(cid, group_id, axis)) continue;
            const auto* comb = module.definitions[cid];
            if (!comb || (comb->Op() != SpvOpIAdd && comb->Op() != SpvOpBitwiseOr) ||
                comb->words.size() != 5 || !IsInt32Type(module, comb->type)) return std::nullopt;
            if (axis == 2 && dimensions == 3 && proof.group_size[2] == 1 && comb->Op() == SpvOpIAdd) {
                bool matched_z_off = false;
                for (unsigned i : {3u, 4u}) {
                    if (component(comb->words[i], group_id, 2) || component(comb->words[i], global_id, 2)) {
                        if (auto off = match_z_offset_term(comb->words[7 - i])) {
                            proof.z_offset = *off;
                            matched_z_off = true;
                            break;
                        }
                    }
                }
                if (matched_z_off) continue;
            }
            bool matched = false;
            for (unsigned i : {3u, 4u}) {
                const Id lhs = PeelInt32PassThrough(module, comb->words[i]);
                if (!component(comb->words[7 - i], local_id, axis)) continue;
                const auto* shift = module.Definition(lhs, SpvOpShiftLeftLogical);
                if (shift && shift->words.size() == 5 && IsInt32Type(module, shift->type) &&
                    component(shift->words[3], group_id, axis)) {
                    const auto bits = ConstantInt32(module, shift->words[4]);
                    matched |= bits && *bits < 31 && (1u << *bits) == proof.group_size[axis];
                }
                if (comb->Op() == SpvOpIAdd) {
                    const auto* mul = module.Definition(lhs, SpvOpIMul);
                    if (mul && mul->words.size() == 5 && IsInt32Type(module, mul->type)) {
                        for (unsigned mi : {3u, 4u}) {
                            if (component(mul->words[mi], group_id, axis)) {
                                const auto gs = ConstantInt32(module, mul->words[7 - mi]);
                                matched |= gs && *gs == proof.group_size[axis];
                            }
                        }
                    }
                }
            }
            if (!matched) return fail(4 + static_cast<int>(axis));
        }
    } else if (global_id && dimensions == 2) {
        // Handle vector shuffle of GlobalInvocationId directly (e.g. GlobalInvocationId.xy).
        const auto* shuf = module.Definition(store.words[2], SpvOpVectorShuffle);
        if (!shuf || shuf->words.size() != 7 || shuf->words[5] != 0 || shuf->words[6] != 1) return fail(7);
        const auto* load = module.Definition(shuf->words[3], SpvOpLoad);
        if (!load || load->words.size() != 4 || load->words[3] != global_id) return fail(8);
    } else if (global_id && dimensions == 3) {
        // Handle direct load of GlobalInvocationId.xyz.
        const auto* load = module.Definition(PeelInt32PassThrough(module, store.words[2]), SpvOpLoad);
        if (!load || load->words.size() != 4 || load->words[3] != global_id) return fail(9);
    } else {
        return fail(10);
    }
    const auto match_coord_axis = [&](Id id) -> std::optional<unsigned> {
        id = PeelInt32PassThrough(module, id);
        for (unsigned axis = 0; axis < dimensions; ++axis) {
            if (coord_ids[axis] && PeelInt32PassThrough(module, coord_ids[axis]) == id) return axis;
            if (component(id, global_id, axis)) return axis;
            if (proof.group_size[axis] == 1 && component(id, group_id, axis)) return axis;
        }
        return std::nullopt;
    };
    const auto is_zero_const = [&](Id id) -> bool {
        const auto* def = module.definitions[id];
        if (!def) return false;
        if (def->Op() == SpvOpConstantNull) return true;
        return def->Op() == SpvOpConstant && def->words.size() == 4 && def->words[3] == 0u;
    };
    const auto is_nonzero_const = [&](Id id) -> bool {
        const auto* def = module.definitions[id];
        return def && def->Op() == SpvOpConstant && def->words.size() == 4 && def->words[3] != 0u;
    };
    const auto peel_bool_select_to_cond = [&](Id int_id) -> std::optional<Id> {
        Id cur = int_id;
        for (unsigned d = 0; d < 4; ++d) {
            const auto* def = module.definitions[cur];
            if (!def) return std::nullopt;
            if ((def->Op() == SpvOpCopyObject || def->Op() == SpvOpBitcast) && def->words.size() == 4) {
                cur = def->words[3];
                continue;
            }
            if (def->Op() == SpvOpSelect && def->words.size() == 6 &&
                is_nonzero_const(def->words[4]) && is_zero_const(def->words[5])) {
                return def->words[3];
            }
            break;
        }
        return std::nullopt;
    };
    const auto commit_bounds = [&](const std::array<std::optional<MetalComputeBoundSource>, 3>& srcs,
                                   bool is_inclusive, unsigned matched_count) -> bool {
        bool all_flat = (matched_count == dimensions);
        for (unsigned a = 0; a < dimensions; ++a) {
            if (!srcs[a] || srcs[a]->from_ssbo) {
                all_flat = false;
                break;
            }
        }
        if (all_flat) {
            std::array<std::uint32_t, 3> words{};
            for (unsigned a = 0; a < dimensions; ++a) words[a] = srcs[a]->dword;
            if (is_inclusive) {
                if (proof.inclusive_bounds && *proof.inclusive_bounds != words) return false;
                proof.inclusive_bounds = words;
            } else {
                if (proof.exclusive_bounds && *proof.exclusive_bounds != words) return false;
                proof.exclusive_bounds = words;
            }
            return true;
        }
        auto& dst = is_inclusive ? proof.dynamic_inclusive_bounds : proof.dynamic_exclusive_bounds;
        for (unsigned a = 0; a < dimensions; ++a) {
            if (!srcs[a]) continue;
            if (dst[a] && *dst[a] != *srcs[a]) return false;
            dst[a] = *srcs[a];
        }
        return true;
    };
    const auto parse_out_of_bounds_or = [&](Id expr) -> bool {
        // Matches OR of out-of-bounds checks per axis:
        //   inclusive: bound < coord[axis] (i.e. coord > bound)
        //   exclusive: coord[axis] >= bound (or bound <= coord[axis])
        // Also decomposes GCN bitmask OR: (0 != (select(c1, nz, 0) | select(c2, nz, 0))).
        std::array<Id, 3> terms{expr};
        unsigned count = 1;
        std::array<std::optional<MetalComputeBoundSource>, 3> srcs{};
        std::array<bool, 3> seen{};
        std::optional<bool> is_inclusive;
        for (unsigned i = 0; i < count; ++i) {
            for (;;) {
                if (const auto* either = module.Definition(terms[i], SpvOpLogicalOr);
                    either && either->words.size() == 5) {
                    if (count == dimensions) return false;
                    terms[i] = either->words[3];
                    terms[count++] = either->words[4];
                    continue;
                }
                if (const auto* ne = module.Definition(terms[i], SpvOpINotEqual);
                    ne && ne->words.size() == 5) {
                    Id nonzero_side = 0;
                    if (ConstantInt32(module, ne->words[3]) == 0u) nonzero_side = ne->words[4];
                    else if (ConstantInt32(module, ne->words[4]) == 0u) nonzero_side = ne->words[3];
                    if (nonzero_side) {
                        std::array<Id, 3> bor_terms{PeelInt32PassThrough(module, nonzero_side)};
                        unsigned bor_count = 1;
                        bool bor_ok = true;
                        for (unsigned bi = 0; bi < bor_count; ++bi) {
                            while (const auto* bor = module.Definition(bor_terms[bi], SpvOpBitwiseOr)) {
                                if (bor->words.size() != 5 || bor_count == dimensions) {
                                    bor_ok = false;
                                    break;
                                }
                                bor_terms[bi] = PeelInt32PassThrough(module, bor->words[3]);
                                bor_terms[bor_count++] = PeelInt32PassThrough(module, bor->words[4]);
                            }
                            if (!bor_ok) break;
                        }
                        if (bor_ok && bor_count >= 1 && count - 1 + bor_count <= dimensions) {
                            std::array<Id, 3> conds{};
                            for (unsigned bi = 0; bi < bor_count; ++bi) {
                                auto c = peel_bool_select_to_cond(bor_terms[bi]);
                                if (!c) {
                                    bor_ok = false;
                                    break;
                                }
                                conds[bi] = *c;
                            }
                            if (bor_ok) {
                                terms[i] = conds[0];
                                for (unsigned bi = 1; bi < bor_count; ++bi) terms[count++] = conds[bi];
                                continue;
                            }
                        }
                    }
                }
                break;
            }
            const auto* cmp = module.definitions[terms[i]];
            if (!cmp || cmp->words.size() != 5) return false;
            std::optional<unsigned> axis;
            std::optional<MetalComputeBoundSource> src;
            bool inc = true;
            if (cmp->Op() == SpvOpSLessThan || cmp->Op() == SpvOpULessThan) {
                axis = match_coord_axis(cmp->words[4]);
                src = read_bound(cmp->words[3]);
                inc = true;
            } else if (cmp->Op() == SpvOpSGreaterThan || cmp->Op() == SpvOpUGreaterThan) {
                axis = match_coord_axis(cmp->words[3]);
                src = read_bound(cmp->words[4]);
                inc = true;
            } else if (cmp->Op() == SpvOpSGreaterThanEqual || cmp->Op() == SpvOpUGreaterThanEqual) {
                axis = match_coord_axis(cmp->words[3]);
                src = read_bound(cmp->words[4]);
                inc = false;
            } else if (cmp->Op() == SpvOpSLessThanEqual || cmp->Op() == SpvOpULessThanEqual) {
                axis = match_coord_axis(cmp->words[4]);
                src = read_bound(cmp->words[3]);
                inc = false;
            }
            if (!axis || !src || seen[*axis]) return false;
            if (is_inclusive && *is_inclusive != inc) return false;
            is_inclusive = inc;
            srcs[*axis] = *src;
            seen[*axis] = true;
        }
        const bool ok_count = (count == dimensions) || (dimensions == 3 && count == 2 && seen[0] && seen[1]);
        if (!ok_count || !is_inclusive) return false;
        return commit_bounds(srcs, *is_inclusive, count);
    };
    const auto parse_in_bounds_and = [&](Id expr) -> bool {
        // Matches AND of in-bounds checks per axis:
        //   exclusive: coord[axis] < bound (or bound > coord[axis])
        //   inclusive: coord[axis] <= bound (or bound >= coord[axis])
        // Also matches square 2D bound: max(x, y) < bound (or bound > max(x, y)).
        if (const auto* cmp = module.definitions[expr]; cmp && cmp->words.size() == 5) {
            Id max_id = 0, bound_id = 0;
            bool inc = false;
            if (cmp->Op() == SpvOpUGreaterThan || cmp->Op() == SpvOpSGreaterThan) {
                bound_id = cmp->words[3];
                max_id = cmp->words[4];
                inc = false;
            } else if (cmp->Op() == SpvOpULessThan || cmp->Op() == SpvOpSLessThan) {
                max_id = cmp->words[3];
                bound_id = cmp->words[4];
                inc = false;
            } else if (cmp->Op() == SpvOpUGreaterThanEqual || cmp->Op() == SpvOpSGreaterThanEqual) {
                bound_id = cmp->words[3];
                max_id = cmp->words[4];
                inc = true;
            } else if (cmp->Op() == SpvOpULessThanEqual || cmp->Op() == SpvOpSLessThanEqual) {
                max_id = cmp->words[3];
                bound_id = cmp->words[4];
                inc = true;
            }
            if (max_id) {
                const auto* ext = module.Definition(PeelInt32PassThrough(module, max_id), SpvOpExtInst);
                if (ext && ext->words.size() == 7 &&
                    (ext->words[4] == GLSLstd450UMax || ext->words[4] == GLSLstd450SMax)) {
                    const auto a0 = match_coord_axis(ext->words[5]);
                    const auto a1 = match_coord_axis(ext->words[6]);
                    const auto src = read_bound(bound_id);
                    if (a0 && a1 && ((*a0 == 0 && *a1 == 1) || (*a0 == 1 && *a1 == 0)) && src) {
                        std::array<std::optional<MetalComputeBoundSource>, 3> srcs{};
                        srcs[0] = *src;
                        srcs[1] = *src;
                        return commit_bounds(srcs, inc, 2);
                    }
                }
            }
        }
        std::array<Id, 3> terms{expr};
        unsigned count = 1;
        std::array<std::optional<MetalComputeBoundSource>, 3> srcs{};
        std::array<bool, 3> seen{};
        std::optional<bool> is_inclusive;
        for (unsigned i = 0; i < count; ++i) {
            while (const auto* both = module.Definition(terms[i], SpvOpLogicalAnd)) {
                if (count == dimensions || both->words.size() != 5) return false;
                terms[i] = both->words[3];
                terms[count++] = both->words[4];
            }
            const auto* cmp = module.definitions[terms[i]];
            if (!cmp || cmp->words.size() != 5) return false;
            std::optional<unsigned> axis;
            std::optional<MetalComputeBoundSource> src;
            bool inc = false;
            if (cmp->Op() == SpvOpSLessThan || cmp->Op() == SpvOpULessThan) {
                axis = match_coord_axis(cmp->words[3]);
                src = read_bound(cmp->words[4]);
                inc = false;
            } else if (cmp->Op() == SpvOpSGreaterThan || cmp->Op() == SpvOpUGreaterThan) {
                axis = match_coord_axis(cmp->words[4]);
                src = read_bound(cmp->words[3]);
                inc = false;
            } else if (cmp->Op() == SpvOpSLessThanEqual || cmp->Op() == SpvOpULessThanEqual) {
                axis = match_coord_axis(cmp->words[3]);
                src = read_bound(cmp->words[4]);
                inc = true;
            } else if (cmp->Op() == SpvOpSGreaterThanEqual || cmp->Op() == SpvOpUGreaterThanEqual) {
                axis = match_coord_axis(cmp->words[4]);
                src = read_bound(cmp->words[3]);
                inc = true;
            }
            if (!axis || !src || seen[*axis]) return false;
            if (is_inclusive && *is_inclusive != inc) return false;
            is_inclusive = inc;
            srcs[*axis] = *src;
            seen[*axis] = true;
        }
        const bool ok_count = (count == dimensions) || (dimensions == 3 && count == 2 && seen[0] && seen[1]);
        if (!ok_count || !is_inclusive) return false;
        return commit_bounds(srcs, *is_inclusive, count);
    };
    const auto bounds_guard_true = [&](Id condition) {
        if (const auto* invert = module.Definition(condition, SpvOpLogicalNot);
            invert && invert->words.size() == 4) {
            return parse_out_of_bounds_or(invert->words[3]);
        }
        return parse_in_bounds_and(condition);
    };
    const auto bounds_guard_false = [&](Id condition) {
        if (const auto* invert = module.Definition(condition, SpvOpLogicalNot);
            invert && invert->words.size() == 4) {
            return parse_in_bounds_and(invert->words[3]);
        }
        return parse_out_of_bounds_or(condition);
    };
    const auto valid_image_guard = [&](Id condition) {
        const auto* test = module.Definition(condition, SpvOpINotEqual);
        if (!test || test->words.size() != 5 || ConstantInt32(module, test->words[4]) != 0u) return false;
        const auto* masked = module.Definition(test->words[3], SpvOpBitwiseAnd);
        if (!masked || masked->words.size() != 5) return false;
        const auto bit = ConstantInt32(module, masked->words[4]);
        const auto* load = module.Definition(masked->words[3], SpvOpLoad);
        if (!bit || !std::has_single_bit(*bit) || !load || load->words.size() != 4 || !IsInt32Type(module, load->type)) return false;
        const auto* chain = module.Definition(load->words[3], SpvOpAccessChain);
        if (!push || !chain || chain->words.size() != 6 || chain->words[3] != push) return false;
        const auto member = ConstantInt32(module, chain->words[4]);
        const auto word = ConstantInt32(module, chain->words[5]);
        const auto* ptr = module.Definition(module.definitions[push]->type, SpvOpTypePointer);
        if (!ptr || ptr->words.size() != 4 || !member || !word || *word >= 2) return false;
        const auto* st = module.Definition(ptr->words[3], SpvOpTypeStruct);
        if (!st || *member >= st->words.size() - 2) return false;
        const auto* vec = module.Definition(st->words[2 + *member], SpvOpTypeVector);
        if (!vec || vec->words.size() != 4 || vec->words[3] != 2 || !IsInt32Type(module, vec->words[2], true)) return false;
        bool aux_images = false;
        for (const auto& ins : module.instructions) {
            const auto w = ins.words;
            if (ins.Op() == SpvOpMemberDecorate && w.size() == 5 && w[1] == st->result &&
                w[2] == *member && w[3] == SpvDecorationOffset) {
                if (w[4] != offsetof(MetalShadGtAuxData, valid_images)) return false;
                aux_images = true;
            }
        }
        if (!aux_images) return false;
        proof.required_image_bits[*word] |= *bit;
        return true;
    };
    struct BasicBlock {
        Id label = 0;
        std::uint16_t term_op = 0;
        Id cond = 0;
        Id target0 = 0;
        Id target1 = 0;
        bool has_store = false;
    };
    std::vector<BasicBlock> blocks;
    std::vector<int> label_to_block(module.definitions.size(), -1);
    int store_block = -1;
    int cur_block = -1;
    for (std::size_t idx = 0; idx < module.instructions.size(); ++idx) {
        const auto& ins = module.instructions[idx];
        const auto w = ins.words;
        if (ins.Op() == SpvOpLabel) {
            cur_block = static_cast<int>(blocks.size());
            blocks.push_back(BasicBlock{.label = ins.result});
            if (ins.result < label_to_block.size()) label_to_block[ins.result] = cur_block;
        }
        if (cur_block < 0) continue;
        if (idx == store_index) {
            blocks[cur_block].has_store = true;
            store_block = cur_block;
        }
        switch (ins.Op()) {
        case SpvOpBranch:
            blocks[cur_block].term_op = SpvOpBranch;
            blocks[cur_block].target0 = w[1];
            break;
        case SpvOpBranchConditional:
            blocks[cur_block].term_op = SpvOpBranchConditional;
            blocks[cur_block].cond = w[1];
            blocks[cur_block].target0 = w[2];
            blocks[cur_block].target1 = w[3];
            break;
        case SpvOpSwitch: case SpvOpReturn: case SpvOpReturnValue:
        case SpvOpKill: case SpvOpUnreachable: case SpvOpTerminateInvocation:
            blocks[cur_block].term_op = ins.Op();
            break;
        default: break;
        }
    }
    const int entry_block = first_block < label_to_block.size() ? label_to_block[first_block] : -1;
    if (entry_block < 0 || store_block < 0) return std::nullopt;
    // Forward reachability from entry_block to verify store_block is reachable.
    std::vector<bool> reachable(blocks.size(), false);
    std::vector<int> stack{entry_block};
    reachable[entry_block] = true;
    while (!stack.empty()) {
        const int b = stack.back();
        stack.pop_back();
        const auto push_lbl = [&](Id lbl) {
            if (lbl < label_to_block.size() && label_to_block[lbl] >= 0 && !reachable[label_to_block[lbl]]) {
                reachable[label_to_block[lbl]] = true;
                stack.push_back(label_to_block[lbl]);
            }
        };
        if (blocks[b].term_op == SpvOpBranch) push_lbl(blocks[b].target0);
        else if (blocks[b].term_op == SpvOpBranchConditional) {
            push_lbl(blocks[b].target0);
            push_lbl(blocks[b].target1);
        }
    }
    if (!reachable[store_block]) return std::nullopt;
    // Backward post-dominance fixed point (handles structured loops without early unguarded exits).
    std::vector<bool> reaches_store(blocks.size(), true);
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        if (blocks[b].has_store) {
            reaches_store[b] = true;
        } else if (blocks[b].term_op != SpvOpBranch && blocks[b].term_op != SpvOpBranchConditional) {
            reaches_store[b] = false;
        }
    }
    // Pre-classify conditional guards without mutating proof until final verification.
    bool changed = true;
    for (std::size_t iter = 0; changed && iter <= blocks.size(); ++iter) {
        changed = false;
        for (std::size_t b = blocks.size(); b-- > 0;) {
            if (blocks[b].has_store || !reaches_store[b]) continue;
            bool next = false;
            if (blocks[b].term_op == SpvOpBranch) {
                const int t = blocks[b].target0 < label_to_block.size() ? label_to_block[blocks[b].target0] : -1;
                next = (t >= 0) && reaches_store[t];
            } else if (blocks[b].term_op == SpvOpBranchConditional) {
                const int t0 = blocks[b].target0 < label_to_block.size() ? label_to_block[blocks[b].target0] : -1;
                const int t1 = blocks[b].target1 < label_to_block.size() ? label_to_block[blocks[b].target1] : -1;
                const bool r0 = (t0 >= 0) && reaches_store[t0];
                const bool r1 = (t1 >= 0) && reaches_store[t1];
                if (r0 && r1) {
                    next = true;
                } else if (r0 && !r1) {
                    auto saved = proof;
                    next = bounds_guard_true(blocks[b].cond) || valid_image_guard(blocks[b].cond);
                    proof = saved;
                } else if (!r0 && r1) {
                    auto saved = proof;
                    next = bounds_guard_false(blocks[b].cond);
                    proof = saved;
                }
            }
            if (next != reaches_store[b]) {
                reaches_store[b] = next;
                changed = true;
            }
        }
    }
    if (!reaches_store[entry_block]) return fail(11);
    // Now commit the guards on all reachable conditional branches that rely on a guard.
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        if (!reachable[b] || blocks[b].has_store || blocks[b].term_op != SpvOpBranchConditional) continue;
        const int t0 = blocks[b].target0 < label_to_block.size() ? label_to_block[blocks[b].target0] : -1;
        const int t1 = blocks[b].target1 < label_to_block.size() ? label_to_block[blocks[b].target1] : -1;
        const bool r0 = (t0 >= 0) && reaches_store[t0];
        const bool r1 = (t1 >= 0) && reaches_store[t1];
        if (r0 && !r1) {
            if (!bounds_guard_true(blocks[b].cond) && !valid_image_guard(blocks[b].cond)) return fail(12);
        } else if (!r0 && r1) {
            if (!bounds_guard_false(blocks[b].cond)) return fail(13);
        }
    }
    return proof;
}

// Prove that a 3D write-only storage image is completely covered by a sequence of 1..4
// chained contiguous Z loops starting at z=0, incrementing z by +1 on every iteration,
// writing (gx, gy, z) on every iteration, and continuing while z < flat[bz].
template <typename ReadFlat>
std::optional<MetalComputeImageCoverage> ProveZLoop3DImageStores(
    const spirv::Module& module, spirv::Id entry, spirv::Id group_id,
    std::span<const std::size_t> store_indices, std::uint32_t set, std::uint32_t binding,
    ReadFlat read_flat) {
    using namespace spirv;
    if (store_indices.empty() || store_indices.size() > 4) return std::nullopt;
    MetalComputeImageCoverage proof{.descriptor_set = set, .descriptor_binding = binding, .dimensions = 3};
    Id local_id = 0, push = 0, first_block = 0;
    for (const auto& ins : module.instructions) {
        const auto w = ins.words;
        if (ins.Op() == SpvOpDecorate && w.size() == 4 && w[2] == SpvDecorationBuiltIn &&
            w[3] == SpvBuiltInLocalInvocationId) {
            if (local_id) return std::nullopt;
            local_id = w[1];
        }
        if (ins.Op() == SpvOpVariable && w.size() == 4 && w[3] == SpvStorageClassPushConstant) {
            if (push) return std::nullopt;
            push = ins.result;
        }
        if (ins.Op() == SpvOpExecutionMode && w.size() == 6 && w[1] == entry && w[2] == SpvExecutionModeLocalSize) {
            proof.group_size = {w[3], w[4], w[5]};
        }
        if (ins.Op() == SpvOpLabel && !first_block) first_block = ins.result;
        if (ins.Op() == SpvOpFunctionCall || ins.Op() == SpvOpExecutionModeId) return std::nullopt;
    }
    if (!group_id || !local_id || !first_block || proof.group_size[2] != 1) return std::nullopt;

    const auto component = [&](Id value, Id variable, unsigned axis) {
        value = PeelInt32PassThrough(module, value);
        const auto* part = module.Definition(value, SpvOpCompositeExtract);
        if (!part || part->words.size() != 5 || part->words[4] != axis) return false;
        const auto* load = module.Definition(part->words[3], SpvOpLoad);
        return load && load->words.size() == 4 && load->words[3] == variable;
    };
    const auto is_global_coord = [&](Id value, unsigned axis) {
        const auto* add = module.Definition(PeelInt32PassThrough(module, value), SpvOpIAdd);
        if (!add || add->words.size() != 5 || !IsInt32Type(module, add->type)) return false;
        for (unsigned i : {3u, 4u}) {
            const auto* shift = module.Definition(PeelInt32PassThrough(module, add->words[i]), SpvOpShiftLeftLogical);
            if (!shift || shift->words.size() != 5 || !IsInt32Type(module, shift->type) ||
                !component(shift->words[3], group_id, axis) || !component(add->words[7 - i], local_id, axis)) continue;
            const auto bits = ConstantInt32(module, shift->words[4]);
            if (bits && *bits < 31 && (1u << *bits) == proof.group_size[axis]) return true;
        }
        return false;
    };
    const auto valid_image_guard = [&](Id condition) {
        const auto* test = module.Definition(condition, SpvOpINotEqual);
        if (!test || test->words.size() != 5 || ConstantInt32(module, test->words[4]) != 0u) return false;
        const auto* masked = module.Definition(test->words[3], SpvOpBitwiseAnd);
        if (!masked || masked->words.size() != 5) return false;
        const auto bit = ConstantInt32(module, masked->words[4]);
        const auto* load = module.Definition(masked->words[3], SpvOpLoad);
        if (!bit || !std::has_single_bit(*bit) || !load || load->words.size() != 4 || !IsInt32Type(module, load->type)) return false;
        const auto* chain = module.Definition(load->words[3], SpvOpAccessChain);
        if (!push || !chain || chain->words.size() != 6 || chain->words[3] != push) return false;
        const auto member = ConstantInt32(module, chain->words[4]);
        const auto word = ConstantInt32(module, chain->words[5]);
        const auto* ptr = module.Definition(module.definitions[push]->type, SpvOpTypePointer);
        if (!ptr || ptr->words.size() != 4 || !member || !word || *word >= 2) return false;
        const auto* st = module.Definition(ptr->words[3], SpvOpTypeStruct);
        if (!st || *member >= st->words.size() - 2) return false;
        const auto* vec = module.Definition(st->words[2 + *member], SpvOpTypeVector);
        if (!vec || vec->words.size() != 4 || vec->words[3] != 2 || !IsInt32Type(module, vec->words[2], true)) return false;
        bool aux_images = false;
        for (const auto& ins : module.instructions) {
            const auto w = ins.words;
            if (ins.Op() == SpvOpMemberDecorate && w.size() == 5 && w[1] == st->result &&
                w[2] == *member && w[3] == SpvDecorationOffset) {
                if (w[4] != offsetof(MetalShadGtAuxData, valid_images)) return false;
                aux_images = true;
            }
        }
        if (!aux_images) return false;
        proof.required_image_bits[*word] |= *bit;
        return true;
    };

    // Index block boundaries and OpLoopMerge headers.
    const std::size_t id_bound = module.definitions.size();
    std::vector<std::size_t> block_start(id_bound, 0), block_end(id_bound, 0);
    std::vector<Id> inst_block(module.instructions.size(), 0);
    std::vector<Id> loop_merge(id_bound, 0), loop_continue(id_bound, 0);
    Id cur_blk = 0;
    for (std::size_t i = 0; i < module.instructions.size(); ++i) {
        const auto& ins = module.instructions[i];
        if (ins.Op() == SpvOpLabel) {
            if (cur_blk) block_end[cur_blk] = i;
            cur_blk = ins.result;
            block_start[cur_blk] = i;
        } else if (ins.Op() == SpvOpFunctionEnd) {
            if (cur_blk) block_end[cur_blk] = i;
            cur_blk = 0;
        }
        inst_block[i] = cur_blk;
        if (cur_blk && ins.Op() == SpvOpLoopMerge && ins.words.size() >= 4) {
            loop_merge[cur_blk] = ins.words[1];
            loop_continue[cur_blk] = ins.words[2];
        }
    }

    struct ZLoop {
        std::size_t store_idx = 0;
        Id header = 0;
        Id merge = 0;
        Id cont = 0;
        Id body = 0;
        Id cond = 0;
        bool body_on_true = true;
        Id z_phi = 0;
        Id z_init = 0;
        Id z_next = 0;
    };
    std::vector<ZLoop> loops;
    Id shared_x = 0, shared_y = 0;
    for (const std::size_t sidx : store_indices) {
        const auto& store = module.instructions[sidx];
        const auto* coord = module.Definition(store.words[2], SpvOpCompositeConstruct);
        if (!coord || coord->words.size() != 6) return std::nullopt;
        const Id cx = coord->words[3];
        const Id cy = coord->words[4];
        const Id cz = PeelInt32PassThrough(module, coord->words[5]);
        if (!is_global_coord(cx, 0) || !is_global_coord(cy, 1)) return std::nullopt;
        if (shared_x && (cx != shared_x || cy != shared_y)) return std::nullopt;
        shared_x = cx;
        shared_y = cy;

        const auto* phi = module.Definition(cz, SpvOpPhi);
        if (!phi || phi->words.size() != 7 || !IsInt32Type(module, phi->type)) return std::nullopt;
        // Find the loop header block containing this OpPhi.
        Id hdr = 0;
        for (std::size_t i = 0; i < module.instructions.size(); ++i) {
            if (module.instructions[i].result == cz) {
                hdr = inst_block[i];
                break;
            }
        }
        if (!hdr || !loop_merge[hdr] || !loop_continue[hdr]) return std::nullopt;
        const Id mrg = loop_merge[hdr];
        const Id cnt = loop_continue[hdr];
        if (block_start[hdr] >= sidx || sidx >= block_start[mrg]) return std::nullopt;
        // Identify preheader init and back-edge increment z + 1.
        // The back-edge predecessor in OpPhi may be cnt itself or a latch block inside [hdr, mrg)
        // reached from cnt via unconditional/constant-true branch that branches back to hdr.
        const auto branches_to = [&](Id blk, Id target) -> bool {
            for (unsigned hop = 0; hop < 3 && blk < id_bound; ++hop) {
                if (blk == target) return true;
                if (block_end[blk] == 0) return false;
                const auto& term = module.instructions[block_end[blk] - 1];
                if (term.Op() == SpvOpBranch && term.words.size() == 2) {
                    blk = term.words[1];
                    continue;
                }
                if (term.Op() == SpvOpBranchConditional && term.words.size() >= 4) {
                    const auto* cdef = module.definitions[term.words[1]];
                    if (cdef && cdef->Op() == SpvOpConstantTrue) { blk = term.words[2]; continue; }
                    if (cdef && cdef->Op() == SpvOpConstantFalse) { blk = term.words[3]; continue; }
                }
                return false;
            }
            return blk == target;
        };
        const auto is_backedge_pred = [&](Id pred) -> bool {
            return pred < id_bound && block_start[pred] >= block_start[hdr] &&
                   block_start[pred] < block_start[mrg] && branches_to(pred, hdr);
        };
        Id z_init = 0, z_next = 0;
        const auto is_inc = [&](Id v) {
            const auto* add = module.Definition(PeelInt32PassThrough(module, v), SpvOpIAdd);
            if (!add || add->words.size() != 5 || !IsInt32Type(module, add->type)) return false;
            return (PeelInt32PassThrough(module, add->words[3]) == cz && ConstantInt32(module, add->words[4]) == 1u) ||
                   (PeelInt32PassThrough(module, add->words[4]) == cz && ConstantInt32(module, add->words[3]) == 1u);
        };
        if (is_backedge_pred(phi->words[4]) && is_inc(phi->words[3])) {
            z_next = phi->words[3];
            z_init = phi->words[5];
        } else if (is_backedge_pred(phi->words[6]) && is_inc(phi->words[5])) {
            z_next = phi->words[5];
            z_init = phi->words[3];
        } else {
            return std::nullopt;
        }
        // Check header branch (following at most 1 unconditional hop): one target goes to merge, the other is body.
        Id cond_blk = hdr;
        if (block_end[cond_blk] > 0 && module.instructions[block_end[cond_blk] - 1].Op() == SpvOpBranch &&
            module.instructions[block_end[cond_blk] - 1].words.size() == 2) {
            cond_blk = module.instructions[block_end[cond_blk] - 1].words[1];
        }
        if (cond_blk >= id_bound || block_end[cond_blk] == 0) return std::nullopt;
        const auto& hterm = module.instructions[block_end[cond_blk] - 1];
        if (hterm.Op() != SpvOpBranchConditional || hterm.words.size() < 4) return std::nullopt;
        Id body = 0;
        bool body_on_true = true;
        if (branches_to(hterm.words[3], mrg) && !branches_to(hterm.words[2], mrg)) {
            body = hterm.words[2];
            body_on_true = true;
        } else if (branches_to(hterm.words[2], mrg) && !branches_to(hterm.words[3], mrg)) {
            body = hterm.words[3];
            body_on_true = false;
        } else {
            return std::nullopt;
        }
        // Check continue block reaches hdr via unconditional or constant-true branches.
        if (!branches_to(cnt, hdr)) return std::nullopt;
        loops.push_back({sidx, hdr, mrg, cnt, body, hterm.words[1], body_on_true, cz, z_init, z_next});
    }
    std::sort(loops.begin(), loops.end(), [&](const ZLoop& a, const ZLoop& b) {
        return block_start[a.header] < block_start[b.header];
    });
    for (std::size_t k = 0; k < loops.size(); ++k) {
        if (k > 0 && block_start[loops[k - 1].merge] > block_start[loops[k].header]) return std::nullopt;
    }

    // Verify each loop body unconditionally reaches its store (modulo valid_image_guard and finite inner loops).
    for (const auto& lp : loops) {
        std::vector<bool> reaches_store(id_bound, false);
        bool reaches = false;
        for (std::size_t idx = block_start[lp.merge]; idx-- > block_start[lp.body];) {
            const auto& ins = module.instructions[idx];
            const auto w = ins.words;
            if (idx == lp.store_idx) reaches = true;
            switch (ins.Op()) {
            case SpvOpLabel:
                if (loop_merge[ins.result] && ins.result != lp.header) {
                    // Finite inner loop: reaching the inner merge block reaches the outer store.
                    reaches = reaches_store[loop_merge[ins.result]];
                }
                reaches_store[ins.result] = reaches;
                reaches = false;
                break;
            case SpvOpBranch:
                reaches = (w[1] == lp.merge) ? false : reaches_store[w[1]];
                break;
            case SpvOpBranchConditional: {
                const bool t_ok = (w[2] != lp.merge) && reaches_store[w[2]];
                const bool f_ok = (w[3] != lp.merge) && reaches_store[w[3]];
                reaches = (t_ok && f_ok) || (t_ok && valid_image_guard(w[1]));
                break;
            }
            case SpvOpSwitch: case SpvOpReturn: case SpvOpReturnValue:
            case SpvOpKill: case SpvOpUnreachable: case SpvOpTerminateInvocation:
                reaches = false;
                break;
            default: break;
            }
        }
        if (!reaches_store[lp.body]) return std::nullopt;
    }

    // Verify loop chaining: z_init[0] == 0, and z_init[k] == exit_z[k-1].
    if (ConstantInt32(module, loops[0].z_init) != 0u) return std::nullopt;
    const auto matches_prev_exit = [&](Id init_id, const ZLoop& prev) {
        init_id = PeelInt32PassThrough(module, init_id);
        if (init_id == prev.z_phi) return true;
        const auto* phi = module.Definition(init_id, SpvOpPhi);
        if (!phi || phi->words.size() < 5) return false;
        bool saw_hdr = false;
        for (std::size_t i = 3; i + 1 < phi->words.size(); i += 2) {
            const Id val = PeelInt32PassThrough(module, phi->words[i]);
            const Id pred = phi->words[i + 1];
            const bool inside_prev = pred < id_bound && block_start[pred] >= block_start[prev.header] &&
                                     block_start[pred] < block_start[prev.merge];
            if (!inside_prev) return false;
            if (val == prev.z_phi) {
                saw_hdr = true;
            } else if (val != prev.z_next) {
                return false;
            }
        }
        return saw_hdr;
    };
    for (std::size_t k = 1; k < loops.size(); ++k) {
        if (!matches_prev_exit(loops[k].z_init, loops[k - 1])) return std::nullopt;
        // Verify merge of loop k-1 unconditionally reaches header of loop k.
        std::vector<bool> reaches_next(id_bound, false);
        reaches_next[loops[k].header] = true;
        bool reaches = false;
        for (std::size_t idx = block_start[loops[k].header]; idx-- > block_start[loops[k - 1].merge];) {
            const auto& ins = module.instructions[idx];
            const auto w = ins.words;
            switch (ins.Op()) {
            case SpvOpLabel:
                reaches_next[ins.result] = reaches;
                reaches = false;
                break;
            case SpvOpBranch:
                reaches = reaches_next[w[1]];
                break;
            case SpvOpBranchConditional:
                reaches = reaches_next[w[2]] && reaches_next[w[3]];
                break;
            case SpvOpSwitch: case SpvOpReturn: case SpvOpReturnValue:
            case SpvOpKill: case SpvOpUnreachable: case SpvOpTerminateInvocation:
                reaches = false;
                break;
            default: break;
            }
        }
        if (!reaches_next[loops[k - 1].merge]) return std::nullopt;
    }

    // Verify outer entry reaches loops[0].header modulo a 2D XY bounds guard.
    Id xy_guard_true_id = 0;
    Id xy_guard_oob_id = 0;
    const auto parse_oob_xy = [&](Id oob_cond) {
        std::array<Id, 2> terms{oob_cond};
        unsigned count = 1;
        std::array<std::uint32_t, 3> words{};
        std::array<bool, 2> seen{};
        for (unsigned i = 0; i < count; ++i) {
            while (const auto* either = module.Definition(terms[i], SpvOpLogicalOr)) {
                if (count == 2 || either->words.size() != 5) return false;
                terms[i] = either->words[3];
                terms[count++] = either->words[4];
            }
            const auto* below = module.definitions[terms[i]];
            if (!below || (below->Op() != SpvOpSLessThan && below->Op() != SpvOpULessThan) ||
                below->words.size() != 5) return false;
            unsigned axis = 2;
            if (below->words[4] == shared_x) axis = 0;
            else if (below->words[4] == shared_y) axis = 1;
            else return false;
            const auto word = read_flat(below->words[3]);
            if (!word || seen[axis]) return false;
            words[axis] = *word;
            seen[axis] = true;
        }
        if (count != 2) return false;
        if (proof.inclusive_bounds && *proof.inclusive_bounds != words) return false;
        proof.inclusive_bounds = words;
        xy_guard_oob_id = oob_cond;
        return true;
    };
    const auto bounds_guard_xy = [&](Id condition) {
        const auto* invert = module.Definition(condition, SpvOpLogicalNot);
        if (!invert || invert->words.size() != 4) return false;
        if (!parse_oob_xy(invert->words[3])) return false;
        xy_guard_true_id = condition;
        return true;
    };
    {
        std::vector<bool> reaches_l0(id_bound, false);
        reaches_l0[loops[0].header] = true;
        bool reaches = false;
        for (std::size_t idx = block_start[loops[0].header]; idx-- > 0;) {
            const auto& ins = module.instructions[idx];
            const auto w = ins.words;
            switch (ins.Op()) {
            case SpvOpLabel:
                reaches_l0[ins.result] = reaches;
                reaches = false;
                break;
            case SpvOpBranch:
                reaches = reaches_l0[w[1]];
                break;
            case SpvOpBranchConditional:
                reaches = (reaches_l0[w[2]] && (reaches_l0[w[3]] || bounds_guard_xy(w[1]))) ||
                          (reaches_l0[w[3]] && !reaches_l0[w[2]] && parse_oob_xy(w[1]));
                break;
            case SpvOpSwitch: case SpvOpReturn: case SpvOpReturnValue:
            case SpvOpKill: case SpvOpUnreachable: case SpvOpTerminateInvocation:
                reaches = false;
                break;
            default: break;
            }
        }
        if (!reaches_l0[first_block]) return std::nullopt;
    }

    // Verify the final loop continues whenever z < flat[bz].
    const auto& last_lp = loops.back();
    Id cont_cond = last_lp.cond;
    bool need_true = last_lp.body_on_true;
    if (const auto* neg = module.Definition(cont_cond, SpvOpLogicalNot); neg && neg->words.size() == 4) {
        cont_cond = neg->words[3];
        need_true = !need_true;
    }
    if (!need_true) return std::nullopt;
    auto is_xy_true_val = [&](Id v) {
        if (xy_guard_true_id && v == xy_guard_true_id) return true;
        const auto* vd = module.definitions[v];
        if (!vd) return false;
        if (vd->Op() == SpvOpConstantTrue) return true;
        if (xy_guard_oob_id && vd->Op() == SpvOpLogicalNot && vd->words.size() == 4 &&
            vd->words[3] == xy_guard_oob_id) return true;
        return false;
    };
    auto is_provably_true_flag = [&](Id flag_id, Id full_cond) {
        if (is_xy_true_val(flag_id)) return true;
        const auto* def = module.definitions[flag_id];
        if (!def) return false;
        if (def->Op() == SpvOpPhi && def->words.size() == 7) {
            const auto in_last = [&](Id p) {
                return p < id_bound && block_start[p] >= block_start[last_lp.header] &&
                       block_start[p] < block_start[last_lp.merge];
            };
            if (in_last(def->words[4]) && def->words[3] == full_cond && is_xy_true_val(def->words[5])) return true;
            if (in_last(def->words[6]) && def->words[5] == full_cond && is_xy_true_val(def->words[3])) return true;
        }
        return false;
    };
    Id z_cmp = cont_cond;
    if (const auto* conj = module.Definition(cont_cond, SpvOpLogicalAnd); conj && conj->words.size() == 5) {
        if (is_provably_true_flag(conj->words[3], cont_cond)) z_cmp = conj->words[4];
        else if (is_provably_true_flag(conj->words[4], cont_cond)) z_cmp = conj->words[3];
        else return std::nullopt;
    }
    const auto* cmp = module.definitions[z_cmp];
    if (!cmp || cmp->words.size() != 5) return std::nullopt;
    std::optional<std::uint32_t> z_bound;
    if ((cmp->Op() == SpvOpULessThan || cmp->Op() == SpvOpSLessThan) &&
        PeelInt32PassThrough(module, cmp->words[3]) == last_lp.z_phi) {
        z_bound = read_flat(cmp->words[4]);
    } else if ((cmp->Op() == SpvOpUGreaterThan || cmp->Op() == SpvOpSGreaterThan) &&
               PeelInt32PassThrough(module, cmp->words[4]) == last_lp.z_phi) {
        z_bound = read_flat(cmp->words[3]);
    }
    if (!z_bound) return std::nullopt;
    proof.z_loop_exclusive_bound = *z_bound;
    return proof;
}

// Prove 2D write-only storage images written as either 1x1 ((2*gx)>>1, (2*gy)>>1) or
// a full 2x2 tile (2*gx + {0,1}, 2*gy + {0,1}) per thread (e.g., mip-chain downsamplers).
std::optional<MetalComputeImageCoverage> Prove2DMultiPixelImageStores(
    const spirv::Module& module, spirv::Id entry, spirv::Id group_id,
    std::span<const std::size_t> store_indices, std::uint32_t set, std::uint32_t binding) {
    using namespace spirv;
    if (store_indices.size() != 1 && store_indices.size() != 4) return std::nullopt;
    MetalComputeImageCoverage proof{.descriptor_set = set, .descriptor_binding = binding, .dimensions = 2};
    Id local_id = 0, push = 0, first_block = 0;
    for (const auto& ins : module.instructions) {
        const auto w = ins.words;
        if (ins.Op() == SpvOpDecorate && w.size() == 4 && w[2] == SpvDecorationBuiltIn &&
            w[3] == SpvBuiltInLocalInvocationId) {
            if (local_id) return std::nullopt;
            local_id = w[1];
        }
        if (ins.Op() == SpvOpVariable && w.size() == 4 && w[3] == SpvStorageClassPushConstant) {
            if (push) return std::nullopt;
            push = ins.result;
        }
        if (ins.Op() == SpvOpExecutionMode && w.size() == 6 && w[1] == entry && w[2] == SpvExecutionModeLocalSize) {
            proof.group_size = {w[3], w[4], w[5]};
        }
        if (ins.Op() == SpvOpLabel && !first_block) first_block = ins.result;
        if (ins.Op() == SpvOpLoopMerge || ins.Op() == SpvOpFunctionCall || ins.Op() == SpvOpExecutionModeId) return std::nullopt;
    }
    if (!group_id || !local_id || !first_block || proof.group_size[2] != 1) return std::nullopt;

    const auto peel_u24 = [&](Id v) {
        v = PeelInt32PassThrough(module, v);
        if (const auto* ext = module.definitions[v];
            ext && (ext->Op() == SpvOpBitFieldUExtract || ext->Op() == SpvOpBitFieldSExtract) &&
            ext->words.size() == 6) {
            const auto off = ConstantInt32(module, ext->words[4]);
            const auto cnt = ConstantInt32(module, ext->words[5]);
            if (off == 0u && cnt && *cnt >= 16u) return PeelInt32PassThrough(module, ext->words[3]);
        }
        return v;
    };
    const auto component = [&](Id value, Id variable, unsigned axis) {
        value = peel_u24(value);
        const auto* part = module.Definition(value, SpvOpCompositeExtract);
        if (!part || part->words.size() != 5 || part->words[4] != axis) return false;
        const auto* load = module.Definition(part->words[3], SpvOpLoad);
        return load && load->words.size() == 4 && load->words[3] == variable;
    };
    const auto is_scaled2_local = [&](Id value, unsigned axis) {
        value = PeelInt32PassThrough(module, value);
        if (const auto* mul = module.Definition(value, SpvOpIMul); mul && mul->words.size() == 5) {
            return (component(mul->words[3], local_id, axis) && ConstantInt32(module, peel_u24(mul->words[4])) == 2u) ||
                   (component(mul->words[4], local_id, axis) && ConstantInt32(module, peel_u24(mul->words[3])) == 2u);
        }
        if (const auto* shl = module.Definition(value, SpvOpShiftLeftLogical); shl && shl->words.size() == 5) {
            return component(shl->words[3], local_id, axis) && ConstantInt32(module, peel_u24(shl->words[4])) == 1u;
        }
        return false;
    };
    const auto is_2x_global = [&](Id value, unsigned axis) {
        const auto* add = module.Definition(PeelInt32PassThrough(module, value), SpvOpIAdd);
        if (!add || add->words.size() != 5 || !IsInt32Type(module, add->type)) return false;
        for (unsigned i : {3u, 4u}) {
            const auto* shl = module.Definition(PeelInt32PassThrough(module, add->words[i]), SpvOpShiftLeftLogical);
            if (!shl || shl->words.size() != 5 || !component(shl->words[3], group_id, axis) ||
                !is_scaled2_local(add->words[7 - i], axis)) continue;
            const auto bits = ConstantInt32(module, shl->words[4]);
            if (bits && *bits >= 1 && *bits < 31 && (1u << (*bits - 1u)) == proof.group_size[axis]) return true;
        }
        return false;
    };
    const auto valid_image_guard = [&](Id condition) {
        const auto* test = module.Definition(condition, SpvOpINotEqual);
        if (!test || test->words.size() != 5 || ConstantInt32(module, test->words[4]) != 0u) return false;
        const auto* masked = module.Definition(test->words[3], SpvOpBitwiseAnd);
        if (!masked || masked->words.size() != 5) return false;
        const auto bit = ConstantInt32(module, masked->words[4]);
        const auto* load = module.Definition(masked->words[3], SpvOpLoad);
        if (!bit || !std::has_single_bit(*bit) || !load || load->words.size() != 4 || !IsInt32Type(module, load->type)) return false;
        const auto* chain = module.Definition(load->words[3], SpvOpAccessChain);
        if (!push || !chain || chain->words.size() != 6 || chain->words[3] != push) return false;
        const auto member = ConstantInt32(module, chain->words[4]);
        const auto word = ConstantInt32(module, chain->words[5]);
        const auto* ptr = module.Definition(module.definitions[push]->type, SpvOpTypePointer);
        if (!ptr || ptr->words.size() != 4 || !member || !word || *word >= 2) return false;
        const auto* st = module.Definition(ptr->words[3], SpvOpTypeStruct);
        if (!st || *member >= st->words.size() - 2) return false;
        const auto* vec = module.Definition(st->words[2 + *member], SpvOpTypeVector);
        if (!vec || vec->words.size() != 4 || vec->words[3] != 2 || !IsInt32Type(module, vec->words[2], true)) return false;
        bool aux_images = false;
        for (const auto& ins : module.instructions) {
            const auto w = ins.words;
            if (ins.Op() == SpvOpMemberDecorate && w.size() == 5 && w[1] == st->result &&
                w[2] == *member && w[3] == SpvDecorationOffset) {
                if (w[4] != offsetof(MetalShadGtAuxData, valid_images)) return false;
                aux_images = true;
            }
        }
        if (!aux_images) return false;
        proof.required_image_bits[*word] |= *bit;
        return true;
    };

    const auto reaches_single_store = [&](std::size_t sidx) -> bool {
        std::vector<bool> reaches_store(module.definitions.size(), false);
        bool reaches = false;
        for (std::size_t idx = module.instructions.size(); idx-- > 0;) {
            const auto& ins = module.instructions[idx];
            const auto w = ins.words;
            if (idx == sidx) reaches = true;
            switch (ins.Op()) {
            case SpvOpLabel:
                reaches_store[ins.result] = reaches;
                reaches = false;
                break;
            case SpvOpBranch:
                reaches = reaches_store[w[1]];
                break;
            case SpvOpBranchConditional:
                reaches = reaches_store[w[2]] && (reaches_store[w[3]] || valid_image_guard(w[1]));
                break;
            case SpvOpSwitch: case SpvOpReturn: case SpvOpReturnValue:
            case SpvOpKill: case SpvOpUnreachable: case SpvOpTerminateInvocation:
                reaches = false;
                break;
            default: break;
            }
        }
        return static_cast<bool>(reaches_store[first_block]);
    };

    if (store_indices.size() == 1) {
        const auto& store = module.instructions[store_indices[0]];
        const auto* coord = module.Definition(store.words[2], SpvOpCompositeConstruct);
        if (!coord || coord->words.size() != 5) return std::nullopt;
        for (unsigned axis = 0; axis < 2; ++axis) {
            const auto* shr = module.Definition(PeelInt32PassThrough(module, coord->words[3 + axis]), SpvOpShiftRightLogical);
            if (!shr || shr->words.size() != 5 || ConstantInt32(module, shr->words[4]) != 1u ||
                !is_2x_global(shr->words[3], axis)) return std::nullopt;
        }
        if (!reaches_single_store(store_indices[0])) return std::nullopt;
        proof.texels_per_thread = {1, 1, 1};
        return proof;
    }

    // 4 stores: verify exact 2x2 tile {base_x + {0,1}, base_y + {0,1}}.
    Id base_x = 0, base_y = 0;
    std::uint32_t tile_mask = 0;
    const auto parse_offset = [&](Id v, Id& base, unsigned axis) -> std::optional<unsigned> {
        v = PeelInt32PassThrough(module, v);
        if (is_2x_global(v, axis)) {
            if (base && base != v) return std::nullopt;
            base = v;
            return 0u;
        }
        if (const auto* add = module.definitions[v];
            add && (add->Op() == SpvOpIAdd || add->Op() == SpvOpBitwiseOr) && add->words.size() == 5) {
            for (unsigned i : {3u, 4u}) {
                const auto c = ConstantInt32(module, add->words[7 - i]);
                const Id b = PeelInt32PassThrough(module, add->words[i]);
                if (c == 1u && is_2x_global(b, axis)) {
                    if (base && base != b) return std::nullopt;
                    base = b;
                    return 1u;
                }
            }
        }
        return std::nullopt;
    };
    for (const std::size_t sidx : store_indices) {
        const auto& store = module.instructions[sidx];
        const auto* coord = module.Definition(store.words[2], SpvOpCompositeConstruct);
        if (!coord || coord->words.size() != 5) return std::nullopt;
        const auto ox = parse_offset(coord->words[3], base_x, 0);
        const auto oy = parse_offset(coord->words[4], base_y, 1);
        if (!ox || !oy || !reaches_single_store(sidx)) return std::nullopt;
        tile_mask |= 1u << (*oy * 2u + *ox);
    }
    if (tile_mask != 0xfu) return std::nullopt;
    proof.texels_per_thread = {2, 2, 1};
    return proof;
}

// Prove 2D write-only half-resolution downsamplers where even-local-id threads (2x2 quad leaders)
// unconditionally write (gx >> 1, gy >> 1) across two complementary branches (e.g. OOB clear vs
// active downsample, as in cs_1939b036).
std::optional<MetalComputeImageCoverage> Prove2DHalfResLeaderStores(
    const spirv::Module& module, spirv::Id entry, spirv::Id group_id,
    std::span<const std::size_t> store_indices, std::uint32_t set, std::uint32_t binding) {
    using namespace spirv;
    if (store_indices.size() != 2) return std::nullopt;
    MetalComputeImageCoverage proof{.descriptor_set = set, .descriptor_binding = binding, .dimensions = 2};
    Id local_id = 0, push = 0, first_block = 0;
    for (const auto& ins : module.instructions) {
        const auto w = ins.words;
        if (ins.Op() == SpvOpDecorate && w.size() == 4 && w[2] == SpvDecorationBuiltIn &&
            w[3] == SpvBuiltInLocalInvocationId) {
            if (local_id) return std::nullopt;
            local_id = w[1];
        }
        if (ins.Op() == SpvOpVariable && w.size() == 4 && w[3] == SpvStorageClassPushConstant) {
            if (push) return std::nullopt;
            push = ins.result;
        }
        if (ins.Op() == SpvOpExecutionMode && w.size() == 6 && w[1] == entry && w[2] == SpvExecutionModeLocalSize) {
            proof.group_size = {w[3], w[4], w[5]};
        }
        if (ins.Op() == SpvOpLabel && !first_block) first_block = ins.result;
        if (ins.Op() == SpvOpLoopMerge || ins.Op() == SpvOpFunctionCall || ins.Op() == SpvOpExecutionModeId) return std::nullopt;
    }
    if (!group_id || !local_id || !first_block || proof.group_size[2] != 1 ||
        proof.group_size[0] < 2 || proof.group_size[1] < 2 ||
        (proof.group_size[0] & 1u) != 0 || (proof.group_size[1] & 1u) != 0) {
        return std::nullopt;
    }

    const auto component = [&](Id value, Id variable, unsigned axis) {
        value = PeelInt32PassThrough(module, value);
        const auto* part = module.Definition(value, SpvOpCompositeExtract);
        if (!part || part->words.size() != 5 || part->words[4] != axis) return false;
        const auto* load = module.Definition(part->words[3], SpvOpLoad);
        return load && load->words.size() == 4 && load->words[3] == variable;
    };
    const auto is_global_id = [&](Id value, unsigned axis) -> bool {
        const auto* add = module.Definition(PeelInt32PassThrough(module, value), SpvOpIAdd);
        if (!add || add->words.size() != 5 || !IsInt32Type(module, add->type)) return false;
        for (unsigned i : {3u, 4u}) {
            const Id g = PeelInt32PassThrough(module, add->words[i]);
            if (!component(add->words[7 - i], local_id, axis)) continue;
            if (const auto* shl = module.Definition(g, SpvOpShiftLeftLogical); shl && shl->words.size() == 5) {
                const auto bits = ConstantInt32(module, shl->words[4]);
                if (bits && *bits < 31 && (1u << *bits) == proof.group_size[axis] &&
                    component(shl->words[3], group_id, axis)) return true;
            }
            if (const auto* mul = module.Definition(g, SpvOpIMul); mul && mul->words.size() == 5) {
                if ((component(mul->words[3], group_id, axis) && ConstantInt32(module, mul->words[4]) == proof.group_size[axis]) ||
                    (component(mul->words[4], group_id, axis) && ConstantInt32(module, mul->words[3]) == proof.group_size[axis])) {
                    return true;
                }
            }
        }
        return false;
    };
    // Match half(g) = (g >> 1) or int(g + extract_bits(g, 31, 1)) >> 1, allowing Phi selection of g.
    const auto peel_phi_global = [&](Id v, unsigned axis) -> bool {
        v = PeelInt32PassThrough(module, v);
        if (is_global_id(v, axis)) return true;
        if (const auto* phi = module.Definition(v, SpvOpPhi); phi && phi->words.size() >= 5) {
            for (std::size_t k = 3; k + 1 < phi->words.size(); k += 2) {
                if (is_global_id(phi->words[k], axis)) return true;
            }
        }
        return false;
    };
    const auto is_half_global = [&](Id value, unsigned axis) -> bool {
        value = PeelInt32PassThrough(module, value);
        const auto* shr = module.definitions[value];
        if (!shr || (shr->Op() != SpvOpShiftRightLogical && shr->Op() != SpvOpShiftRightArithmetic) ||
            shr->words.size() != 5 || ConstantInt32(module, shr->words[4]) != 1u) {
            return false;
        }
        const Id lhs = PeelInt32PassThrough(module, shr->words[3]);
        if (peel_phi_global(lhs, axis)) return true;
        // Signed div-by-2 rounding: g + extract_bits(g, 31, 1) (identical to g >> 1 for non-negative g).
        if (const auto* add = module.Definition(lhs, SpvOpIAdd); add && add->words.size() == 5) {
            for (unsigned i : {3u, 4u}) {
                const Id base = PeelInt32PassThrough(module, add->words[i]);
                const Id sign = PeelInt32PassThrough(module, add->words[7 - i]);
                const auto* ext = module.Definition(sign, SpvOpBitFieldUExtract);
                if (ext && ext->words.size() == 6 && PeelInt32PassThrough(module, ext->words[3]) == base &&
                    ConstantInt32(module, ext->words[4]) == 31u && ConstantInt32(module, ext->words[5]) == 1u &&
                    peel_phi_global(base, axis)) {
                    return true;
                }
            }
        }
        return false;
    };
    for (const std::size_t sidx : store_indices) {
        const auto& store = module.instructions[sidx];
        const auto* coord = module.Definition(store.words[2], SpvOpCompositeConstruct);
        if (!coord || coord->words.size() != 5 ||
            !is_half_global(coord->words[3], 0) || !is_half_global(coord->words[4], 1)) {
            return std::nullopt;
        }
    }

    const auto valid_image_guard = [&](Id condition) {
        const auto* test = module.Definition(condition, SpvOpINotEqual);
        if (!test || test->words.size() != 5 || ConstantInt32(module, test->words[4]) != 0u) return false;
        const auto* masked = module.Definition(test->words[3], SpvOpBitwiseAnd);
        if (!masked || masked->words.size() != 5) return false;
        const auto bit = ConstantInt32(module, masked->words[4]);
        const auto* load = module.Definition(masked->words[3], SpvOpLoad);
        if (!bit || !std::has_single_bit(*bit) || !load || load->words.size() != 4 || !IsInt32Type(module, load->type)) return false;
        const auto* chain = module.Definition(load->words[3], SpvOpAccessChain);
        if (!push || !chain || chain->words.size() != 6 || chain->words[3] != push) return false;
        const auto member = ConstantInt32(module, chain->words[4]);
        const auto word = ConstantInt32(module, chain->words[5]);
        const auto* ptr = module.Definition(module.definitions[push]->type, SpvOpTypePointer);
        if (!ptr || ptr->words.size() != 4 || !member || !word || *word >= 2) return false;
        const auto* st = module.Definition(ptr->words[3], SpvOpTypeStruct);
        if (!st || *member >= st->words.size() - 2) return false;
        const auto* vec = module.Definition(st->words[2 + *member], SpvOpTypeVector);
        if (!vec || vec->words.size() != 4 || vec->words[3] != 2 || !IsInt32Type(module, vec->words[2], true)) return false;
        bool aux_images = false;
        for (const auto& ins : module.instructions) {
            const auto w = ins.words;
            if (ins.Op() == SpvOpMemberDecorate && w.size() == 5 && w[1] == st->result &&
                w[2] == *member && w[3] == SpvDecorationOffset) {
                if (w[4] != offsetof(MetalShadGtAuxData, valid_images)) return false;
                aux_images = true;
            }
        }
        if (!aux_images) return false;
        proof.required_image_bits[*word] |= *bit;
        return true;
    };

    // Check if an ID evaluates to true for every even-local-id thread ((lid.x & 1)==0 && (lid.y & 1)==0)
    // given a fixed truth assignment for one boolean split condition `split_cond = split_val`.
    auto is_even_lid_bit = [&](Id cond) -> bool {
        const auto* eq = module.Definition(cond, SpvOpIEqual);
        if (!eq || eq->words.size() != 5) return false;
        for (unsigned i : {3u, 4u}) {
            if (ConstantInt32(module, eq->words[i]) != 0u) continue;
            const auto* band = module.Definition(PeelInt32PassThrough(module, eq->words[7 - i]), SpvOpBitwiseAnd);
            if (!band || band->words.size() != 5) continue;
            for (unsigned j : {3u, 4u}) {
                if (ConstantInt32(module, band->words[j]) != 1u) continue;
                const Id v = PeelInt32PassThrough(module, band->words[7 - j]);
                if (component(v, local_id, 0) || component(v, local_id, 1)) return true;
                if (const auto* phi = module.Definition(v, SpvOpPhi); phi && phi->words.size() >= 5) {
                    for (std::size_t k = 3; k + 1 < phi->words.size(); k += 2) {
                        if (component(phi->words[k], local_id, 0) || component(phi->words[k], local_id, 1)) return true;
                    }
                }
            }
        }
        return false;
    };

    // Find all distinct non-valid-image branch conditions and verify that for some single split
    // condition C, BOTH C=true and C=false reach at least one of the two stores for even-local-id threads.
    std::vector<Id> candidate_splits;
    for (const auto& ins : module.instructions) {
        if (ins.Op() == SpvOpBranchConditional && ins.words.size() >= 4) {
            const Id c = ins.words[1];
            const auto* cd = module.definitions[c];
            if (cd && cd->Op() == SpvOpLogicalNot && cd->words.size() == 4) {
                candidate_splits.push_back(cd->words[3]);
            }
        }
    }
    for (const Id split_id : candidate_splits) {
        auto eval_bool = [&](auto& self, Id id, bool split_val, unsigned depth) -> std::optional<bool> {
            if (depth > 8 || !id || id >= module.definitions.size()) return std::nullopt;
            if (id == split_id) return split_val;
            if (is_even_lid_bit(id)) return true;
            const auto* def = module.definitions[id];
            if (!def) return std::nullopt;
            if (def->Op() == SpvOpConstantTrue) return true;
            if (def->Op() == SpvOpConstantFalse) return false;
            if (def->Op() == SpvOpLogicalNot && def->words.size() == 4) {
                if (auto v = self(self, def->words[3], split_val, depth + 1)) return !*v;
            } else if (def->Op() == SpvOpLogicalAnd && def->words.size() == 5) {
                auto a = self(self, def->words[3], split_val, depth + 1);
                auto b = self(self, def->words[4], split_val, depth + 1);
                if (a && b) return *a && *b;
                if ((a && !*a) || (b && !*b)) return false;
            } else if (def->Op() == SpvOpLogicalOr && def->words.size() == 5) {
                auto a = self(self, def->words[3], split_val, depth + 1);
                auto b = self(self, def->words[4], split_val, depth + 1);
                if (a && b) return *a || *b;
                if ((a && *a) || (b && *b)) return true;
            }
            return std::nullopt;
        };
        auto reaches_any_store = [&](bool split_val) -> bool {
            std::vector<bool> reaches_store(module.definitions.size(), false);
            bool reaches = false;
            for (std::size_t idx = module.instructions.size(); idx-- > 0;) {
                const auto& ins = module.instructions[idx];
                const auto w = ins.words;
                if (idx == store_indices[0] || idx == store_indices[1]) reaches = true;
                switch (ins.Op()) {
                case SpvOpLabel:
                    reaches_store[ins.result] = reaches;
                    reaches = false;
                    break;
                case SpvOpBranch:
                    reaches = reaches_store[w[1]];
                    break;
                case SpvOpBranchConditional: {
                    const auto known = eval_bool(eval_bool, w[1], split_val, 0);
                    if (known) {
                        reaches = *known ? reaches_store[w[2]] : reaches_store[w[3]];
                    } else {
                        reaches = reaches_store[w[2]] && (reaches_store[w[3]] || valid_image_guard(w[1]));
                    }
                    break;
                }
                case SpvOpSwitch: case SpvOpReturn: case SpvOpReturnValue:
                case SpvOpKill: case SpvOpUnreachable: case SpvOpTerminateInvocation:
                    reaches = false;
                    break;
                default: break;
                }
            }
            return static_cast<bool>(reaches_store[first_block]);
        };
        if (reaches_any_store(true) && reaches_any_store(false)) {
            proof.texels_per_thread = {1, 1, 1};
            proof.group_divisor = {2, 2, 1};
            return proof;
        }
    }
    return std::nullopt;
}

// Prove single-workgroup 8x8x4 2D mip-pyramid downsamplers (e.g. cs_abe4841041c56817)
// where tx = (lid.z & 1) * 8 + lid.x, ty = (lid.z >> 1) * 8 + lid.y cover 16x16 threads:
//   - 4 stores at (2*tx + {0,1}, 2*ty + {0,1}) -> 32x32 (single_workgroup_only, tpt={4,4,1})
//   - 1 store at (tx, ty) unconditionally -> 16x16 (single_workgroup_only, tpt={2,2,1})
//   - 1 store at (tx, ty) under (lid.z == 0) -> 8x8 (single_workgroup_only, tpt={1,1,1})
//   - 1 store at (tx, ty) under (lid.z == 0 && max(tx, ty) < N) for N in {4,2} -> NxN
//   - 1 store at (0, 0) under (lid.z == 0 && max(tx, ty) < 1) -> 1x1
std::optional<MetalComputeImageCoverage> Prove2DLocalZPyramidStores(
    const spirv::Module& module, spirv::Id entry,
    const std::vector<std::size_t>& store_indices,
    std::uint32_t set, std::uint32_t binding) {
    using namespace spirv;
    if (store_indices.size() != 1 && store_indices.size() != 4) return std::nullopt;
    std::array<std::uint32_t, 3> local_size{};
    Id local_inv_var = 0;
    Id first_block = 0;
    bool in_entry = false;
    for (const auto& ins : module.instructions) {
        const auto w = ins.words;
        if (ins.Op() == SpvOpExecutionMode && w.size() == 6 && w[1] == entry &&
            w[2] == SpvExecutionModeLocalSize) {
            local_size = {w[3], w[4], w[5]};
        } else if (ins.Op() == SpvOpExecutionModeId) {
            return std::nullopt;
        } else if (ins.Op() == SpvOpDecorate && w.size() == 4 && w[2] == SpvDecorationBuiltIn &&
            w[3] == SpvBuiltInLocalInvocationId) {
            local_inv_var = w[1];
        } else if (ins.Op() == SpvOpFunction) {
            in_entry = (ins.result == entry);
        } else if (ins.Op() == SpvOpFunctionEnd) {
            in_entry = false;
        } else if (in_entry) {
            if (ins.Op() == SpvOpLoopMerge || ins.Op() == SpvOpFunctionCall) return std::nullopt;
            if (ins.Op() == SpvOpLabel && !first_block) first_block = ins.result;
        }
    }
    if (local_size != std::array<std::uint32_t, 3>{8, 8, 4} || !local_inv_var || !first_block) {
        return std::nullopt;
    }

    const auto is_lid_comp = [&](Id v, std::uint32_t axis) -> bool {
        v = PeelInt32PassThrough(module, v);
        if (const auto* ex = module.Definition(v, SpvOpCompositeExtract);
            ex && ex->words.size() == 5 && ex->words[4] == axis) {
            const auto* ld = module.Definition(ex->words[3], SpvOpLoad);
            return ld && ld->words.size() >= 4 && ld->words[3] == local_inv_var;
        }
        if (const auto* ld = module.Definition(v, SpvOpLoad); ld && ld->words.size() >= 4) {
            const auto* ac = module.Definition(ld->words[3], SpvOpAccessChain);
            return ac && ac->words.size() == 5 && ac->words[3] == local_inv_var &&
                   ConstantInt32(module, ac->words[4]) == axis;
        }
        return false;
    };
    const auto peel_u24 = [&](Id v) -> Id {
        v = PeelInt32PassThrough(module, v);
        if (const auto* bf = module.Definition(v, SpvOpBitFieldUExtract);
            bf && bf->words.size() == 6 && ConstantInt32(module, bf->words[4]) == 0u &&
            ConstantInt32(module, bf->words[5]) == 24u) {
            return PeelInt32PassThrough(module, bf->words[3]);
        }
        return v;
    };
    const auto is_tiled_coord = [&](Id v, unsigned axis) -> bool {
        v = PeelInt32PassThrough(module, v);
        const auto* add = module.Definition(v, SpvOpIAdd);
        if (!add || add->words.size() != 5) return false;
        for (unsigned i : {3u, 4u}) {
            if (!is_lid_comp(add->words[i], axis)) continue;
            const Id other = PeelInt32PassThrough(module, add->words[7 - i]);
            const auto* mul = module.Definition(other, SpvOpIMul);
            if (!mul || mul->words.size() != 5) continue;
            for (unsigned j : {3u, 4u}) {
                if (ConstantInt32(module, mul->words[j]) != 8u) continue;
                const Id q = peel_u24(mul->words[7 - j]);
                if (axis == 0) {
                    const auto* band = module.Definition(q, SpvOpBitwiseAnd);
                    if (band && band->words.size() == 5 &&
                        ((ConstantInt32(module, band->words[3]) == 1u && is_lid_comp(band->words[4], 2)) ||
                         (ConstantInt32(module, band->words[4]) == 1u && is_lid_comp(band->words[3], 2)))) {
                        return true;
                    }
                } else {
                    const auto* shr = module.Definition(q, SpvOpShiftRightLogical);
                    if (shr && shr->words.size() == 5 && ConstantInt32(module, shr->words[4]) == 1u &&
                        is_lid_comp(shr->words[3], 2)) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    MetalComputeImageCoverage proof{set, binding, local_size};
    proof.dimensions = 2;
    proof.single_workgroup_only = true;

    const auto valid_image_guard = [&](Id cond) -> bool {
        const auto* cmp = module.Definition(cond, SpvOpINotEqual);
        if (!cmp || cmp->words.size() != 5) return false;
        Id mask = 0;
        if (ConstantInt32(module, cmp->words[3]) == 0u) mask = cmp->words[4];
        else if (ConstantInt32(module, cmp->words[4]) == 0u) mask = cmp->words[3];
        else return false;
        const auto* bit_and = module.Definition(mask, SpvOpBitwiseAnd);
        if (!bit_and || bit_and->words.size() != 5) return false;
        Id loaded = 0;
        std::optional<std::uint32_t> bit;
        if ((bit = ConstantInt32(module, bit_and->words[3])) && *bit) loaded = bit_and->words[4];
        else if ((bit = ConstantInt32(module, bit_and->words[4])) && *bit) loaded = bit_and->words[3];
        else return false;
        const auto* load = module.Definition(loaded, SpvOpLoad);
        if (!load || load->words.size() < 4) return false;
        const auto* chain = module.Definition(load->words[3], SpvOpAccessChain);
        if (!chain || chain->words.size() != 6) return false;
        const Id push = chain->words[3];
        const auto* push_def = module.Definition(push, SpvOpVariable);
        if (!push_def || push_def->words.size() < 4 || push_def->words[3] != SpvStorageClassPushConstant) return false;
        const auto member = ConstantInt32(module, chain->words[4]);
        const auto word = ConstantInt32(module, chain->words[5]);
        const auto* ptr = module.Definition(module.definitions[push]->type, SpvOpTypePointer);
        if (!ptr || ptr->words.size() != 4 || !member || !word || *word >= 2) return false;
        const auto* st = module.Definition(ptr->words[3], SpvOpTypeStruct);
        if (!st || *member >= st->words.size() - 2) return false;
        const auto* vec = module.Definition(st->words[2 + *member], SpvOpTypeVector);
        if (!vec || vec->words.size() != 4 || vec->words[3] != 2 || !IsInt32Type(module, vec->words[2], true)) return false;
        bool aux_images = false;
        for (const auto& ins : module.instructions) {
            const auto w = ins.words;
            if (ins.Op() == SpvOpMemberDecorate && w.size() == 5 && w[1] == st->result &&
                w[2] == *member && w[3] == SpvDecorationOffset) {
                if (w[4] != offsetof(MetalShadGtAuxData, valid_images)) return false;
                aux_images = true;
            }
        }
        if (!aux_images) return false;
        proof.required_image_bits[*word] |= *bit;
        return true;
    };

    const auto is_lz_zero = [&](Id cond) -> bool {
        const auto* eq = module.Definition(cond, SpvOpIEqual);
        if (!eq || eq->words.size() != 5) return false;
        return (ConstantInt32(module, eq->words[3]) == 0u && is_lid_comp(eq->words[4], 2)) ||
               (ConstantInt32(module, eq->words[4]) == 0u && is_lid_comp(eq->words[3], 2));
    };
    const auto is_max_tx_ty = [&](Id v) -> bool {
        v = PeelInt32PassThrough(module, v);
        const auto* ext = module.Definition(v, SpvOpExtInst);
        if (!ext || ext->words.size() != 7 || ext->words[4] != 41u /* GLSLstd450UMax */) return false;
        return (is_tiled_coord(ext->words[5], 0) && is_tiled_coord(ext->words[6], 1)) ||
               (is_tiled_coord(ext->words[5], 1) && is_tiled_coord(ext->words[6], 0));
    };
    const auto match_pyramid_bound = [&](Id cond) -> std::optional<std::uint32_t> {
        if (is_lz_zero(cond)) return 8u;
        const auto* land = module.Definition(cond, SpvOpLogicalAnd);
        if (!land || land->words.size() != 5) return std::nullopt;
        Id cmp_id = 0;
        if (is_lz_zero(land->words[3])) cmp_id = land->words[4];
        else if (is_lz_zero(land->words[4])) cmp_id = land->words[3];
        else return std::nullopt;
        const auto* cmp = module.definitions[cmp_id];
        if (!cmp || cmp->words.size() != 5) return std::nullopt;
        if (cmp->Op() == SpvOpUGreaterThan && is_max_tx_ty(cmp->words[4])) {
            return ConstantInt32(module, cmp->words[3]);
        }
        if (cmp->Op() == SpvOpULessThan && is_max_tx_ty(cmp->words[3])) {
            return ConstantInt32(module, cmp->words[4]);
        }
        return std::nullopt;
    };

    const auto reaches_single_store = [&](std::size_t sidx, std::uint32_t* min_bound_out) -> bool {
        std::vector<bool> reaches_store(module.definitions.size(), false);
        bool reaches = false;
        std::uint32_t min_bound = 16u;
        for (std::size_t idx = module.instructions.size(); idx-- > 0;) {
            const auto& ins = module.instructions[idx];
            const auto w = ins.words;
            if (idx == sidx) reaches = true;
            switch (ins.Op()) {
            case SpvOpLabel:
                reaches_store[ins.result] = reaches;
                reaches = false;
                break;
            case SpvOpBranch:
                reaches = reaches_store[w[1]];
                break;
            case SpvOpBranchConditional:
                if (reaches_store[w[2]] && reaches_store[w[3]]) {
                    reaches = true;
                } else if (reaches_store[w[2]] && !reaches_store[w[3]]) {
                    if (valid_image_guard(w[1])) {
                        reaches = true;
                    } else if (min_bound_out) {
                        if (const auto b = match_pyramid_bound(w[1])) {
                            min_bound = std::min(min_bound, *b);
                            reaches = true;
                        } else {
                            reaches = false;
                        }
                    } else {
                        reaches = false;
                    }
                } else {
                    reaches = false;
                }
                break;
            case SpvOpSwitch: case SpvOpReturn: case SpvOpReturnValue:
            case SpvOpKill: case SpvOpUnreachable: case SpvOpTerminateInvocation:
                reaches = false;
                break;
            default: break;
            }
        }
        if (min_bound_out) *min_bound_out = min_bound;
        return static_cast<bool>(reaches_store[first_block]);
    };

    if (store_indices.size() == 4) {
        std::uint32_t tile_mask = 0;
        const auto parse_2x = [&](Id v, unsigned axis) -> std::optional<unsigned> {
            v = PeelInt32PassThrough(module, v);
            if (const auto* shl = module.Definition(v, SpvOpShiftLeftLogical);
                shl && shl->words.size() == 5 && ConstantInt32(module, shl->words[4]) == 1u &&
                is_tiled_coord(shl->words[3], axis)) {
                return 0u;
            }
            if (const auto* add = module.definitions[v];
                add && (add->Op() == SpvOpIAdd || add->Op() == SpvOpBitwiseOr) && add->words.size() == 5) {
                for (unsigned i : {3u, 4u}) {
                    if (ConstantInt32(module, add->words[7 - i]) != 1u) continue;
                    const Id b = PeelInt32PassThrough(module, add->words[i]);
                    if (const auto* shl = module.Definition(b, SpvOpShiftLeftLogical);
                        shl && shl->words.size() == 5 && ConstantInt32(module, shl->words[4]) == 1u &&
                        is_tiled_coord(shl->words[3], axis)) {
                        return 1u;
                    }
                    if (const auto* mul = module.Definition(b, SpvOpIMul); mul && mul->words.size() == 5) {
                        for (unsigned j : {3u, 4u}) {
                            if (ConstantInt32(module, mul->words[j]) == 2u &&
                                is_tiled_coord(peel_u24(mul->words[7 - j]), axis)) {
                                return 1u;
                            }
                        }
                    }
                }
            }
            return std::nullopt;
        };
        for (const std::size_t sidx : store_indices) {
            const auto& store = module.instructions[sidx];
            const auto* coord = module.Definition(store.words[2], SpvOpCompositeConstruct);
            if (!coord || coord->words.size() != 5) return std::nullopt;
            const auto ox = parse_2x(coord->words[3], 0);
            const auto oy = parse_2x(coord->words[4], 1);
            if (!ox || !oy || !reaches_single_store(sidx, nullptr)) return std::nullopt;
            tile_mask |= 1u << (*oy * 2u + *ox);
        }
        if (tile_mask != 0xfu) return std::nullopt;
        proof.texels_per_thread = {4, 4, 1};
        proof.group_divisor = {1, 1, 1};
        return proof;
    }

    // 1 store: either (tx, ty) covering 16x16 / 8x8 / 4x4 / 2x2, or constant (0, 0) covering 1x1.
    const auto& store = module.instructions[store_indices[0]];
    const auto* coord_def = module.definitions[store.words[2]];
    if (!coord_def) return std::nullopt;
    std::uint32_t bound = 16u;
    if (!reaches_single_store(store_indices[0], &bound)) return std::nullopt;
    if (coord_def->Op() == SpvOpCompositeConstruct && coord_def->words.size() == 5) {
        if (is_tiled_coord(coord_def->words[3], 0) && is_tiled_coord(coord_def->words[4], 1)) {
            if (bound == 16u) {
                proof.texels_per_thread = {2, 2, 1};
                proof.group_divisor = {1, 1, 1};
                return proof;
            }
            if (bound == 8u || bound == 4u || bound == 2u || bound == 1u) {
                proof.texels_per_thread = {1, 1, 1};
                proof.group_divisor = {8u / bound, 8u / bound, 1u};
                return proof;
            }
        }
        if (ConstantInt32(module, coord_def->words[3]) == 0u &&
            ConstantInt32(module, coord_def->words[4]) == 0u) {
            proof.texels_per_thread = {1, 1, 1};
            proof.group_divisor = {8u, 8u, 1u};
            return proof;
        }
    } else if (coord_def->Op() == SpvOpConstantNull ||
               (coord_def->Op() == SpvOpConstantComposite && coord_def->words.size() == 5 &&
                ConstantInt32(module, coord_def->words[3]) == 0u &&
                ConstantInt32(module, coord_def->words[4]) == 0u)) {
        proof.texels_per_thread = {1, 1, 1};
        proof.group_divisor = {8u, 8u, 1u};
        return proof;
    }
    return std::nullopt;
}

} // namespace

std::optional<std::vector<MetalComputeImageLod>> ResolveComputeImageLods(
    const MetalVerifiedShaderStage& stage, std::optional<MetalComputeImageCoverage>* coverage) {
    if (coverage) coverage->reset();
    std::vector<MetalComputeImageCoverage> list;
    auto result = ResolveComputeImageLods(stage, coverage ? &list : nullptr);
    if (coverage && list.size() == 1) *coverage = list.front();
    return result;
}

std::optional<std::vector<MetalComputeImageLod>> ResolveComputeImageLods(
    const MetalVerifiedShaderStage& stage, std::vector<MetalComputeImageCoverage>* coverages) {
    if (coverages) coverages->clear();
    using namespace spirv;
    const Words code = stage.program.spirv;
    constexpr std::size_t kMaxWords = 1048576;
    constexpr std::uint32_t kMaxBound = 262144;
    if (code.size() < 5 || code.size() > kMaxWords || code[0] != SpvMagicNumber ||
        code[3] == 0 || code[3] > kMaxBound) {
        return std::nullopt;
    }

    Module module{code, {}, std::vector<const Instruction*>(code[3])};
    if (!module.Parse()) return std::nullopt;

    const std::size_t id_bound = module.definitions.size();
    struct DescriptorInfo {
        std::optional<std::uint32_t> set;
        std::optional<std::uint32_t> binding;
        bool ambiguous = false;
        bool non_writable = false;
    };
    std::vector<DescriptorInfo> descriptors(id_bound);
    std::vector<std::optional<std::uint32_t>> array_strides(id_bound);
    std::vector<std::optional<std::uint32_t>> member0_offsets(id_bound);
    std::vector<bool> block_types(id_bound);
    std::vector<bool> member0_non_writable(id_bound);

    Id workgroup_id = 0;
    bool workgroup_id_ambiguous = false;
    Id entry_function = 0;
    std::uint32_t entry_model = 0;
    std::size_t entry_count = 0;
    std::size_t function_count = 0;
    bool queries_image_size = false;

    for (const auto& ins : module.instructions) {
        const auto w = ins.words;
        switch (ins.Op()) {
        case SpvOpGroupDecorate:
        case SpvOpGroupMemberDecorate:
            return std::nullopt;
        case SpvOpEntryPoint:
            if (w.size() >= 3) {
                ++entry_count;
                entry_model = w[1];
                entry_function = w[2];
            }
            break;
        case SpvOpFunction:
            ++function_count;
            break;
        case SpvOpImageQuerySize:
        case SpvOpImageQuerySizeLod:
            queries_image_size = true;
            break;
        case SpvOpDecorate:
            if (w.size() == 4 && w[2] == SpvDecorationDescriptorSet) {
                auto& d = descriptors[w[1]];
                if (d.set && *d.set != w[3]) d.ambiguous = true;
                d.set = w[3];
            } else if (w.size() == 4 && w[2] == SpvDecorationBinding) {
                auto& d = descriptors[w[1]];
                if (d.binding && *d.binding != w[3]) d.ambiguous = true;
                d.binding = w[3];
            } else if (w.size() == 3 && w[2] == SpvDecorationNonWritable) {
                descriptors[w[1]].non_writable = true;
            } else if (w.size() == 4 && w[2] == SpvDecorationBuiltIn && w[3] == SpvBuiltInWorkgroupId) {
                if (workgroup_id && workgroup_id != w[1]) workgroup_id_ambiguous = true;
                workgroup_id = w[1];
            } else if (w.size() == 4 && w[2] == SpvDecorationArrayStride) {
                array_strides[w[1]] = w[3];
            } else if (w.size() == 3 && (w[2] == SpvDecorationBlock || w[2] == SpvDecorationBufferBlock)) {
                block_types[w[1]] = true;
            }
            break;
        case SpvOpMemberDecorate:
            if (w.size() == 5 && w[2] == 0 && w[3] == SpvDecorationOffset) {
                member0_offsets[w[1]] = w[4];
            } else if (w.size() == 4 && w[2] == 0 && w[3] == SpvDecorationNonWritable) {
                member0_non_writable[w[1]] = true;
            }
            break;
        default: break;
        }
    }
    if (workgroup_id_ambiguous) workgroup_id = 0;

    // Count all IDs bound to each (set, binding) so aliased descriptor declarations are rejected.
    std::unordered_map<std::uint64_t, std::uint32_t> binding_counts;
    for (const auto& d : descriptors) {
        if (d.set && d.binding) ++binding_counts[BindingKey(*d.set, *d.binding)];
    }
    const auto is_unique_descriptor = [&](Id id) -> bool {
        const auto& d = descriptors[id];
        return d.set && d.binding && !d.ambiguous &&
               binding_counts[BindingKey(*d.set, *d.binding)] == 1;
    };

    // Verify the SRT flat buffer binding is unique, 32-bit dword-addressed, NonWritable, and never
    // written or escaped through any pointer use in the module.
    Id immutable_flat_var = 0;
    if (stage.srt && stage.srt->flat_buffer) {
        const auto flat_set = stage.srt->flat_buffer->descriptor_set;
        const auto flat_binding = stage.srt->flat_buffer->descriptor_binding;
        const bool stage_marks_writable = std::ranges::any_of(stage.buffers, [&](const auto& buf) {
            return buf.descriptor_set == flat_set && buf.descriptor_binding == flat_binding && buf.writable;
        });
        if (!stage_marks_writable) {
            Id candidate = 0;
            for (const auto& ins : module.instructions) {
                if (ins.Op() != SpvOpVariable || ins.words.size() < 4 ||
                    ins.words[3] != SpvStorageClassStorageBuffer) {
                    continue;
                }
                const auto& d = descriptors[ins.result];
                if (d.set == flat_set && d.binding == flat_binding && is_unique_descriptor(ins.result)) {
                    candidate = ins.result;
                    break;
                }
            }
            if (candidate) {
                const auto* var = module.Definition(candidate, SpvOpVariable);
                const auto* ptr = var ? module.Definition(var->type, SpvOpTypePointer) : nullptr;
                const auto* structure = ptr && ptr->words[2] == SpvStorageClassStorageBuffer
                    ? module.Definition(ptr->words[3], SpvOpTypeStruct)
                    : nullptr;
                const auto* array = structure && structure->words.size() == 3
                    ? module.Definition(structure->words[2], SpvOpTypeRuntimeArray)
                    : nullptr;
                const bool layout_ok = array && block_types[structure->result] &&
                    member0_offsets[structure->result] == 0u &&
                    array_strides[array->result] == 4u &&
                    IsInt32Type(module, array->words[2]) &&
                    (descriptors[candidate].non_writable || member0_non_writable[structure->result]);
                if (layout_ok) {
                    std::vector<bool> flat_chains(id_bound);
                    for (const auto& ins : module.instructions) {
                        if ((ins.Op() == SpvOpAccessChain || ins.Op() == SpvOpInBoundsAccessChain) &&
                            ins.words.size() >= 4 && ins.words[3] == candidate) {
                            flat_chains[ins.result] = true;
                        }
                    }
                    bool immutable = true;
                    for (const auto& ins : module.instructions) {
                        const auto op = ins.Op();
                        if (IsMetadataOrInterfaceOp(op)) continue;
                        for (const auto operand : ins.id_operands) {
                            const auto ref = ins.words[operand];
                            if (ref == candidate) {
                                if (operand != 3 ||
                                    (op != SpvOpArrayLength &&
                                     !((op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain) &&
                                       flat_chains[ins.result]))) {
                                    immutable = false;
                                    break;
                                }
                            } else if (flat_chains[ref]) {
                                if (op != SpvOpLoad || operand != 3 || ins.words.size() != 4) {
                                    immutable = false;
                                    break;
                                }
                            }
                        }
                        if (!immutable) break;
                    }
                    if (immutable) immutable_flat_var = candidate;
                }
            }
        }
    }

    const auto read_flat_dword = [&](Id id) -> std::optional<std::uint32_t> {
        if (!immutable_flat_var) return std::nullopt;
        id = PeelInt32PassThrough(module, id);
        const auto* load = module.Definition(id, SpvOpLoad);
        if (!load || load->words.size() != 4 || !IsInt32Type(module, load->type)) return std::nullopt;
        const auto* chain = module.definitions[load->words[3]];
        if (!chain || (chain->Op() != SpvOpAccessChain && chain->Op() != SpvOpInBoundsAccessChain) ||
            chain->words.size() != 6 || chain->words[3] != immutable_flat_var) {
            return std::nullopt;
        }
        const auto member = ConstantInt32(module, chain->words[4]);
        const auto dword = ConstantInt32(module, chain->words[5]);
        if (!member || *member != 0 || !dword) return std::nullopt;
        const auto* dword_def = module.definitions[chain->words[5]];
        if (!dword_def || (IsSignedInt32Type(module, dword_def->type) && (*dword & 0x80000000u) != 0)) {
            return std::nullopt;
        }
        return *dword;
    };

    // Inventory immutable uint32[] storage buffers for SSBO-sourced coverage bounds.
    struct ImmutableSsboInfo {
        bool valid = false;
        std::uint32_t set = 0;
        std::uint32_t binding = 0;
    };
    std::vector<ImmutableSsboInfo> immutable_ssbos(id_bound);
    Id push_constant_var = 0;
    {
        std::vector<Id> ssbo_candidates;
        std::vector<Id> ssbo_chain_owner(id_bound, 0);
        for (const auto& ins : module.instructions) {
            if (ins.Op() != SpvOpVariable || ins.words.size() != 4) continue;
            if (ins.words[3] == SpvStorageClassPushConstant) {
                push_constant_var = ins.result;
                continue;
            }
            if ((ins.words[3] != SpvStorageClassStorageBuffer && ins.words[3] != SpvStorageClassUniform) ||
                ins.result == immutable_flat_var ||
                !descriptors[ins.result].set || !descriptors[ins.result].binding) {
                continue;
            }
            const auto* ptr = module.Definition(ins.type, SpvOpTypePointer);
            const auto* st = ptr && ptr->words.size() == 4 ? module.Definition(ptr->words[3], SpvOpTypeStruct) : nullptr;
            const auto* arr = st && st->words.size() == 3 ? module.Definition(st->words[2], SpvOpTypeRuntimeArray) : nullptr;
            if (arr && arr->words.size() == 3 && IsInt32Type(module, arr->words[2])) {
                immutable_ssbos[ins.result] = {true, *descriptors[ins.result].set, *descriptors[ins.result].binding};
                ssbo_candidates.push_back(ins.result);
            }
        }
        if (!ssbo_candidates.empty()) {
            for (const auto& ins : module.instructions) {
                if ((ins.Op() == SpvOpAccessChain || ins.Op() == SpvOpInBoundsAccessChain) &&
                    ins.words.size() >= 4 && ins.words[3] < id_bound && immutable_ssbos[ins.words[3]].valid) {
                    ssbo_chain_owner[ins.result] = ins.words[3];
                }
            }
            for (const auto& ins : module.instructions) {
                const auto op = ins.Op();
                if (IsMetadataOrInterfaceOp(op)) continue;
                for (const auto operand : ins.id_operands) {
                    const auto ref = ins.words[operand];
                    if (ref >= id_bound) continue;
                    if (immutable_ssbos[ref].valid) {
                        if (operand != 3 ||
                            (op != SpvOpArrayLength &&
                             !((op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain) &&
                               ssbo_chain_owner[ins.result] == ref))) {
                            immutable_ssbos[ref].valid = false;
                        }
                    } else if (const Id owner = ssbo_chain_owner[ref]; owner && immutable_ssbos[owner].valid) {
                        if (op != SpvOpLoad || operand != 3 || ins.words.size() != 4) {
                            immutable_ssbos[owner].valid = false;
                        }
                    }
                }
            }
        }
    }

    const auto match_valid_buffer_bit = [&](Id cond, std::array<std::uint32_t, 2>& out_bits) -> bool {
        const auto* test = module.Definition(cond, SpvOpINotEqual);
        if (!test || test->words.size() != 5) return false;
        Id mask_id = 0;
        if (ConstantInt32(module, test->words[4]) == 0u) mask_id = test->words[3];
        else if (ConstantInt32(module, test->words[3]) == 0u) mask_id = test->words[4];
        if (!mask_id) return false;
        const auto* masked = module.Definition(mask_id, SpvOpBitwiseAnd);
        if (!masked || masked->words.size() != 5) return false;
        std::optional<std::uint32_t> bit;
        Id load_id = 0;
        if ((bit = ConstantInt32(module, masked->words[4]))) load_id = masked->words[3];
        else if ((bit = ConstantInt32(module, masked->words[3]))) load_id = masked->words[4];
        const auto* load = load_id ? module.Definition(load_id, SpvOpLoad) : nullptr;
        if (!bit || !std::has_single_bit(*bit) || !load || load->words.size() != 4 ||
            !IsInt32Type(module, load->type)) return false;
        const auto* chain = module.Definition(load->words[3], SpvOpAccessChain);
        if (!push_constant_var || !chain || chain->words.size() != 6 || chain->words[3] != push_constant_var) {
            return false;
        }
        const auto member = ConstantInt32(module, chain->words[4]);
        const auto word = ConstantInt32(module, chain->words[5]);
        const auto* ptr = module.Definition(module.definitions[push_constant_var]->type, SpvOpTypePointer);
        if (!ptr || ptr->words.size() != 4 || !member || !word || *word >= 2) return false;
        const auto* st = module.Definition(ptr->words[3], SpvOpTypeStruct);
        if (!st || *member >= st->words.size() - 2) return false;
        const auto* vec = module.Definition(st->words[2 + *member], SpvOpTypeVector);
        if (!vec || vec->words.size() != 4 || vec->words[3] != 2 || !IsInt32Type(module, vec->words[2], true)) {
            return false;
        }
        bool is_valid_bufs = false;
        for (const auto& ins : module.instructions) {
            const auto w = ins.words;
            if (ins.Op() == SpvOpMemberDecorate && w.size() == 5 && w[1] == st->result &&
                w[2] == *member && w[3] == SpvDecorationOffset) {
                if (w[4] != offsetof(MetalShadGtAuxData, valid_buffers)) return false;
                is_valid_bufs = true;
            }
        }
        if (!is_valid_bufs) return false;
        out_bits[*word] |= *bit;
        return true;
    };

    // Map each label to its unique conditional-branch predecessor for RobustBufferValue OpPhi matching.
    struct RobustPhiPred {
        Id cond = 0;
        Id other_lbl = 0;
        bool single = true;
        bool is_true_branch = false;
    };
    std::vector<RobustPhiPred> phi_preds(id_bound);
    {
        for (const auto& ins : module.instructions) {
            if (ins.Op() == SpvOpBranchConditional && ins.words.size() >= 4) {
                const Id cond = ins.words[1];
                const Id t_lbl = ins.words[2];
                const Id f_lbl = ins.words[3];
                if (t_lbl < id_bound) {
                    if (phi_preds[t_lbl].cond == 0) phi_preds[t_lbl] = {cond, f_lbl, true, true};
                    else phi_preds[t_lbl].single = false;
                }
                if (f_lbl < id_bound) {
                    if (phi_preds[f_lbl].cond == 0) phi_preds[f_lbl] = {cond, t_lbl, true, false};
                    else phi_preds[f_lbl].single = false;
                }
            } else if (ins.Op() == SpvOpBranch && ins.words.size() == 2) {
                const Id dst = ins.words[1];
                if (dst < id_bound && phi_preds[dst].cond != 0) phi_preds[dst].single = false;
            }
        }
    }

    const auto read_bound_word = [&](Id id) -> std::optional<MetalComputeBoundSource> {
        id = PeelInt32PassThrough(module, id);
        if (auto dw = read_flat_dword(id)) {
            return MetalComputeBoundSource{.dword = *dw, .from_ssbo = false};
        }
        Id load_id = id;
        Id guard_id = 0;
        if (const auto* sel = module.Definition(id, SpvOpSelect);
            sel && sel->words.size() == 6 && ConstantInt32(module, sel->words[5]) == 0u) {
            guard_id = sel->words[3];
            load_id = PeelInt32PassThrough(module, sel->words[4]);
        } else if (const auto* phi = module.Definition(id, SpvOpPhi); phi && phi->words.size() == 7) {
            const Id v0 = phi->words[3], l0 = phi->words[4];
            const Id v1 = phi->words[5], l1 = phi->words[6];
            Id val_id = 0, val_lbl = 0, zero_lbl = 0;
            if (ConstantInt32(module, v1) == 0u) {
                val_id = v0; val_lbl = l0; zero_lbl = l1;
            } else if (ConstantInt32(module, v0) == 0u) {
                val_id = v1; val_lbl = l1; zero_lbl = l0;
            } else {
                return std::nullopt;
            }
            if (val_lbl >= id_bound || zero_lbl >= id_bound ||
                !phi_preds[val_lbl].single || !phi_preds[zero_lbl].single ||
                !phi_preds[val_lbl].is_true_branch || phi_preds[zero_lbl].is_true_branch ||
                phi_preds[val_lbl].cond == 0 ||
                phi_preds[val_lbl].other_lbl != zero_lbl ||
                phi_preds[zero_lbl].cond != phi_preds[val_lbl].cond) {
                return std::nullopt;
            }
            guard_id = phi_preds[val_lbl].cond;
            load_id = PeelInt32PassThrough(module, val_id);
        }
        const auto* load = module.Definition(load_id, SpvOpLoad);
        if (!load || load->words.size() != 4 || !IsInt32Type(module, load->type)) return std::nullopt;
        const auto* chain = module.definitions[load->words[3]];
        if (!chain || (chain->Op() != SpvOpAccessChain && chain->Op() != SpvOpInBoundsAccessChain) ||
            chain->words.size() != 6) return std::nullopt;
        const Id bvar = chain->words[3];
        if (bvar >= id_bound || !immutable_ssbos[bvar].valid) return std::nullopt;
        if (ConstantInt32(module, chain->words[4]) != 0u) return std::nullopt;
        Id idx_id = PeelInt32PassThrough(module, chain->words[5]);
        if (const auto* idx_sel = module.Definition(idx_id, SpvOpSelect);
            idx_sel && idx_sel->words.size() == 6 && ConstantInt32(module, idx_sel->words[5]) == 0u) {
            if (guard_id && idx_sel->words[3] != guard_id) return std::nullopt;
            guard_id = idx_sel->words[3];
            idx_id = PeelInt32PassThrough(module, idx_sel->words[4]);
        }
        const auto dword = ConstantInt32(module, idx_id);
        if (!dword) return std::nullopt;
        const auto* dword_def = module.definitions[idx_id];
        if (!dword_def || (IsSignedInt32Type(module, dword_def->type) && (*dword & 0x80000000u) != 0)) {
            return std::nullopt;
        }
        MetalComputeBoundSource src{
            .dword = *dword,
            .from_ssbo = true,
            .descriptor_set = immutable_ssbos[bvar].set,
            .descriptor_binding = immutable_ssbos[bvar].binding,
        };
        if (guard_id) {
            const auto check_len = [&](Id cid) -> bool {
                const auto* lt = module.Definition(cid, SpvOpULessThan);
                if (!lt || lt->words.size() != 5 || ConstantInt32(module, lt->words[3]) != *dword) return false;
                const auto* al = module.Definition(PeelInt32PassThrough(module, lt->words[4]), SpvOpArrayLength);
                return al && al->words.size() == 5 && al->words[3] == bvar && al->words[4] == 0u;
            };
            bool guard_ok = check_len(guard_id);
            if (!guard_ok) {
                if (const auto* land = module.Definition(guard_id, SpvOpLogicalAnd); land && land->words.size() == 5) {
                    guard_ok = (check_len(land->words[3]) && match_valid_buffer_bit(land->words[4], src.required_buffer_bits)) ||
                               (check_len(land->words[4]) && match_valid_buffer_bit(land->words[3], src.required_buffer_bits));
                }
            }
            if (!guard_ok) return std::nullopt;
        }
        return src;
    };

    struct ResolvedLod {
        std::uint32_t level_or_dword;
        bool from_flat_buffer;
        std::int32_t level_offset;
    };
    const auto resolve_storage_lod = [&](Id id) -> std::optional<ResolvedLod> {
        if (const auto literal = ConstantInt32(module, id)) {
            return ResolvedLod{*literal, false, 0};
        }
        if (const auto dword = read_flat_dword(id)) {
            return ResolvedLod{*dword, true, 0};
        }
        return std::nullopt;
    };
    const auto resolve_sampled_lod = [&](Id id) -> std::optional<ResolvedLod> {
        id = PeelInt32PassThrough(module, id);
        const auto* def = module.definitions[id];
        if (!def || !IsInt32Type(module, def->type)) return std::nullopt;
        if (const auto literal = ConstantInt32(module, id)) {
            return ResolvedLod{*literal, false, 0};
        }
        if (const auto dword = read_flat_dword(id)) {
            return ResolvedLod{*dword, true, 0};
        }
        if (def->Op() == SpvOpIAdd && def->words.size() == 5) {
            const auto lhs = def->words[3];
            const auto rhs = def->words[4];
            if (const auto dword = read_flat_dword(lhs)) {
                if (const auto delta = ConstantInt32(module, rhs)) {
                    return ResolvedLod{*dword, true, std::bit_cast<std::int32_t>(*delta)};
                }
            }
            if (const auto dword = read_flat_dword(rhs)) {
                if (const auto delta = ConstantInt32(module, lhs)) {
                    return ResolvedLod{*dword, true, std::bit_cast<std::int32_t>(*delta)};
                }
            }
        } else if (def->Op() == SpvOpISub && def->words.size() == 5) {
            const auto lhs = def->words[3];
            const auto rhs = def->words[4];
            if (const auto dword = read_flat_dword(lhs)) {
                if (const auto sub = ConstantInt32(module, rhs); sub && *sub != 0x80000000u) {
                    return ResolvedLod{*dword, true, -std::bit_cast<std::int32_t>(*sub)};
                }
            }
        }
        return std::nullopt;
    };

    const auto resolve_array_layer = [&](Id coordinate) -> std::optional<MetalComputeLayerIndex> {
        if (!workgroup_id) return std::nullopt;
        const auto* xyz = module.Definition(coordinate, SpvOpCompositeConstruct);
        if (!xyz || xyz->words.size() != 6) return std::nullopt;
        const auto* add = module.Definition(xyz->words[5], SpvOpIAdd);
        if (!add || add->words.size() != 5 || !IsInt32Type(module, add->type, true)) return std::nullopt;
        for (const auto [group, offset] : {std::pair{add->words[3], add->words[4]},
                                           std::pair{add->words[4], add->words[3]}}) {
            const auto* group_z = module.Definition(group, SpvOpCompositeExtract);
            if (!group_z || group_z->words.size() != 5 || group_z->words[4] != 2) continue;
            const auto* load = module.Definition(group_z->words[3], SpvOpLoad);
            if (!load || load->words.size() != 4 || load->words[3] != workgroup_id) continue;
            const auto* mul = module.Definition(offset, SpvOpIMul);
            if (!mul || mul->words.size() != 5 || !IsInt32Type(module, mul->type, true)) continue;
            for (const auto [factor, value] : {std::pair{mul->words[3], mul->words[4]},
                                               std::pair{mul->words[4], mul->words[3]}}) {
                const auto scale = ConstantInt32(module, factor);
                if (!scale) continue;
                if (const auto dword = read_flat_dword(value)) {
                    return MetalComputeLayerIndex{*dword, *scale};
                }
            }
        }
        return std::nullopt;
    };

    // Infer must-hold immutable flat-buffer branch conditions per block in a single GLCompute entry.
    const bool single_compute_entry =
        entry_count == 1 && entry_model == SpvExecutionModelGLCompute && entry_function != 0;
    std::vector<Id> instruction_block(module.instructions.size(), 0);
    std::vector<bool> block_reachable(id_bound, false);
    std::vector<std::vector<MetalComputeFlatCondition>> block_conditions(id_bound);
    if (single_compute_entry && function_count == 1 && immutable_flat_var) {
        const auto extract_flat_condition = [&](Id cond_id) -> std::optional<MetalComputeFlatCondition> {
            bool negated = false;
            for (unsigned depth = 0; depth < 8; ++depth) {
                const auto* def = module.definitions[cond_id];
                if (!def) return std::nullopt;
                if (def->Op() == SpvOpLogicalNot && def->words.size() == 4) {
                    negated = !negated;
                    cond_id = def->words[3];
                    continue;
                }
                if ((def->Op() == SpvOpIEqual || def->Op() == SpvOpINotEqual) && def->words.size() == 5) {
                    const auto lhs = def->words[3];
                    const auto rhs = def->words[4];
                    const bool not_equal = (def->Op() == SpvOpINotEqual) != negated;
                    if (const auto dword = read_flat_dword(lhs)) {
                        if (const auto val = ConstantInt32(module, rhs)) {
                            return MetalComputeFlatCondition{*dword, *val, not_equal};
                        }
                    }
                    if (const auto dword = read_flat_dword(rhs)) {
                        if (const auto val = ConstantInt32(module, lhs)) {
                            return MetalComputeFlatCondition{*dword, *val, not_equal};
                        }
                    }
                }
                return std::nullopt;
            }
            return std::nullopt;
        };

        struct CfgEdge {
            Id from;
            std::optional<MetalComputeFlatCondition> fact;
        };
        std::vector<bool> valid_label(id_bound, false);
        std::vector<std::vector<Id>> successors(id_bound);
        std::vector<std::vector<CfgEdge>> predecessors(id_bound);
        Id entry_label = 0;
        bool cfg_valid = true;
        bool in_function = false;
        Id current_label = 0;
        for (std::size_t idx = 0; idx < module.instructions.size() && cfg_valid; ++idx) {
            const auto& ins = module.instructions[idx];
            if (ins.Op() == SpvOpFunction) {
                if (ins.result != entry_function) {
                    cfg_valid = false;
                    break;
                }
                in_function = true;
                continue;
            }
            if (ins.Op() == SpvOpFunctionEnd) {
                in_function = false;
                current_label = 0;
                continue;
            }
            if (!in_function) continue;
            if (ins.Op() == SpvOpLabel) {
                current_label = ins.result;
                valid_label[current_label] = true;
                if (!entry_label) entry_label = current_label;
                instruction_block[idx] = current_label;
                continue;
            }
            if (!current_label) continue;
            instruction_block[idx] = current_label;
            const bool is_block_end =
                idx + 1 >= module.instructions.size() ||
                module.instructions[idx + 1].Op() == SpvOpLabel ||
                module.instructions[idx + 1].Op() == SpvOpFunctionEnd;
            if (!is_block_end) continue;
            const auto w = ins.words;
            switch (ins.Op()) {
            case SpvOpBranch:
                if (w.size() != 2) { cfg_valid = false; break; }
                successors[current_label].push_back(w[1]);
                predecessors[w[1]].push_back({current_label, std::nullopt});
                break;
            case SpvOpBranchConditional: {
                if (w.size() < 4) { cfg_valid = false; break; }
                const Id true_lbl = w[2];
                const Id false_lbl = w[3];
                const auto fact = true_lbl != false_lbl ? extract_flat_condition(w[1]) : std::nullopt;
                successors[current_label].push_back(true_lbl);
                successors[current_label].push_back(false_lbl);
                predecessors[true_lbl].push_back({current_label, fact});
                predecessors[false_lbl].push_back(
                    {current_label,
                     fact ? std::optional<MetalComputeFlatCondition>{{fact->dword, fact->value, !fact->not_equal}}
                          : std::nullopt});
                break;
            }
            case SpvOpSwitch:
                if (w.size() < 3) { cfg_valid = false; break; }
                for (const auto operand : ins.id_operands) {
                    if (operand < 2) continue;
                    successors[current_label].push_back(w[operand]);
                    predecessors[w[operand]].push_back({current_label, std::nullopt});
                }
                break;
            case SpvOpReturn:
            case SpvOpReturnValue:
            case SpvOpKill:
            case SpvOpUnreachable:
            case SpvOpTerminateInvocation:
                break;
            default:
                cfg_valid = false;
                break;
            }
        }
        if (cfg_valid && entry_label) {
            for (Id blk = 0; blk < id_bound && cfg_valid; ++blk) {
                for (const Id succ : successors[blk]) {
                    if (succ >= id_bound || !valid_label[succ]) cfg_valid = false;
                }
            }
        }
        if (cfg_valid && entry_label) {
            std::vector<Id> bfs{entry_label};
            block_reachable[entry_label] = true;
            for (std::size_t q = 0; q < bfs.size(); ++q) {
                for (const Id succ : successors[bfs[q]]) {
                    if (!block_reachable[succ]) {
                        block_reachable[succ] = true;
                        bfs.push_back(succ);
                    }
                }
            }
            std::vector<bool> initialized(id_bound, false);
            initialized[entry_label] = true;
            bool changed = true;
            const std::size_t max_iterations = std::min<std::size_t>(bfs.size() * 4 + 16, 4096);
            for (std::size_t iter = 0; changed && iter < max_iterations; ++iter) {
                changed = false;
                for (const Id blk : bfs) {
                    if (blk == entry_label) continue;
                    bool have_in = false;
                    std::vector<MetalComputeFlatCondition> next_facts;
                    for (const auto& edge : predecessors[blk]) {
                        if (!block_reachable[edge.from] || !initialized[edge.from]) continue;
                        auto edge_facts = block_conditions[edge.from];
                        if (edge.fact) {
                            edge_facts.push_back(*edge.fact);
                            CanonicalizeConditions(edge_facts);
                        }
                        if (!have_in) {
                            next_facts = std::move(edge_facts);
                            have_in = true;
                        } else {
                            next_facts = IntersectConditions(next_facts, edge_facts);
                        }
                    }
                    if (have_in && (!initialized[blk] || next_facts != block_conditions[blk])) {
                        block_conditions[blk] = std::move(next_facts);
                        initialized[blk] = true;
                        changed = true;
                    }
                }
            }
            if (changed) {
                // Did not converge within iteration budget: conservatively discard all facts.
                std::fill(block_reachable.begin(), block_reachable.end(), false);
            }
        }
    }

    // Inventory storage, sampled 2D/Cube image, and sampler descriptor variables.
    std::vector<Id> storage_vars;
    std::vector<bool> is_storage_var(id_bound, false);
    std::vector<bool> is_storage_array_var(id_bound, false);
    std::vector<Id> storage_image_type(id_bound, 0);
    std::vector<Id> sampled2d_vars;
    std::vector<bool> is_sampled2d_var(id_bound, false);
    std::vector<Id> sampled2d_image_type(id_bound, 0);
    std::vector<bool> is_sampler_var(id_bound, false);
    std::vector<Id> sampler_type_of(id_bound, 0);

    for (const auto& ins : module.instructions) {
        if (ins.Op() != SpvOpVariable || ins.words.size() < 4 ||
            ins.words[3] != SpvStorageClassUniformConstant) {
            continue;
        }
        if (!is_unique_descriptor(ins.result)) continue;
        const auto* ptr = module.Definition(ins.type, SpvOpTypePointer);
        if (!ptr || ptr->words.size() != 4 || ptr->words[2] != SpvStorageClassUniformConstant) continue;
        if (const auto* smp = module.Definition(ptr->words[3], SpvOpTypeSampler)) {
            is_sampler_var[ins.result] = true;
            sampler_type_of[ins.result] = smp->result;
            continue;
        }
        const auto* img = module.Definition(ptr->words[3], SpvOpTypeImage);
        if (!img || img->words.size() < 9) continue;
        const auto dim = img->words[3];
        const auto depth = img->words[4];
        const auto arrayed = img->words[5];
        const auto ms = img->words[6];
        const auto sampled = img->words[7];
        if (sampled == 2) {
            is_storage_var[ins.result] = true;
            storage_image_type[ins.result] = img->result;
            if (dim == SpvDim2D && arrayed == 1 && ms == 0) is_storage_array_var[ins.result] = true;
            storage_vars.push_back(ins.result);
        } else if (single_compute_entry && (dim == SpvDim2D || dim == SpvDimCube) &&
                   depth == 0 && ms == 0 && sampled == 1) {
            is_sampled2d_var[ins.result] = true;
            sampled2d_image_type[ins.result] = img->result;
            sampled2d_vars.push_back(ins.result);
        }
    }

    // Map loaded image/sampler SSA values and OpSampledImage back to their descriptor variables.
    std::vector<Id> storage_val_owner(id_bound, 0);
    std::vector<Id> sampled2d_val_owner(id_bound, 0);
    std::vector<Id> sampler_val_owner(id_bound, 0);
    struct CombinedSampledOwner {
        Id image_var = 0;
        Id sampler_var = 0;
    };
    std::vector<CombinedSampledOwner> sampled_combined_owner(id_bound);
    for (const auto& ins : module.instructions) {
        if (ins.Op() == SpvOpLoad && ins.words.size() == 4) {
            const Id source = ins.words[3];
            if (is_storage_var[source] && ins.type == storage_image_type[source]) {
                storage_val_owner[ins.result] = source;
            } else if (is_sampled2d_var[source] && ins.type == sampled2d_image_type[source]) {
                sampled2d_val_owner[ins.result] = source;
            } else if (is_sampler_var[source] && ins.type == sampler_type_of[source]) {
                sampler_val_owner[ins.result] = source;
            }
        } else if (ins.Op() == SpvOpSampledImage && ins.words.size() == 5) {
            const Id img_owner = sampled2d_val_owner[ins.words[3]];
            const Id smp_owner = sampler_val_owner[ins.words[4]];
            if (img_owner) {
                sampled_combined_owner[ins.result] = {img_owner, smp_owner};
            }
        }
    }

    // Track all uses of every descriptor variable and loaded image value conservatively.
    std::vector<bool> storage_invalid(id_bound, false);
    std::vector<bool> sampled2d_invalid(id_bound, false);
    bool storage_global_invalid = false;
    std::vector<std::pair<Id, std::size_t>> storage_accesses;
    std::vector<std::pair<Id, std::size_t>> sampled2d_fetches;
    struct SampledExplicitAccess {
        Id image_var;
        Id sampler_var;
        std::size_t idx;
    };
    std::vector<SampledExplicitAccess> sampled2d_explicit_samples;

    for (std::size_t idx = 0; idx < module.instructions.size(); ++idx) {
        const auto& ins = module.instructions[idx];
        const auto op = ins.Op();
        const auto w = ins.words;
        if (op == SpvOpImageSparseRead || op == SpvOpImageTexelPointer) {
            const Id target = (op == SpvOpImageTexelPointer && w.size() > 3)
                ? w[3]
                : (w.size() > 3 ? storage_val_owner[w[3]] : 0);
            if (target && is_storage_var[target]) {
                storage_invalid[target] = true;
            } else {
                storage_global_invalid = true;
            }
        } else if (op == SpvOpImageRead || op == SpvOpImageWrite) {
            const std::size_t img_operand = op == SpvOpImageWrite ? 1 : 3;
            const Id owner = w.size() > img_operand ? storage_val_owner[w[img_operand]] : 0;
            if (!owner) {
                storage_global_invalid = true;
            } else {
                storage_accesses.emplace_back(owner, idx);
            }
        }

        if (IsMetadataOrInterfaceOp(op)) continue;
        for (const auto operand : ins.id_operands) {
            const Id ref = w[operand];
            if (is_storage_var[ref]) {
                if (op != SpvOpLoad || operand != 3 || w.size() != 4 || storage_val_owner[ins.result] != ref) {
                    storage_invalid[ref] = true;
                }
            } else if (const Id owner = storage_val_owner[ref]) {
                const bool allowed =
                    (op == SpvOpImageWrite && operand == 1) ||
                    ((op == SpvOpImageRead || op == SpvOpImageQuerySize || op == SpvOpImageQuerySizeLod ||
                      op == SpvOpImageQueryLevels || op == SpvOpImageQueryFormat || op == SpvOpImageQueryOrder) &&
                     operand == 3);
                if (!allowed) storage_invalid[owner] = true;
            } else if (is_sampled2d_var[ref]) {
                if (op != SpvOpLoad || operand != 3 || w.size() != 4 || sampled2d_val_owner[ins.result] != ref) {
                    sampled2d_invalid[ref] = true;
                }
            } else if (const Id owner = sampled2d_val_owner[ref]) {
                if (op == SpvOpImageFetch && operand == 3) {
                    sampled2d_fetches.emplace_back(owner, idx);
                } else if (op == SpvOpSampledImage && operand == 3) {
                    if (!sampled_combined_owner[ins.result].sampler_var) {
                        sampled2d_invalid[owner] = true;
                    }
                } else if (op == SpvOpImageQuerySizeLod && operand == 3 && w.size() == 5 &&
                           ConstantInt32(module, w[4]) == 0u) {
                    // Base-mip dimension queries do not read texels and remain valid whenever any mip prefix is bound.
                } else {
                    sampled2d_invalid[owner] = true;
                }
            } else if (const auto comb = sampled_combined_owner[ref]; comb.image_var != 0) {
                if (op == SpvOpImageSampleExplicitLod && operand == 3) {
                    sampled2d_explicit_samples.push_back({comb.image_var, comb.sampler_var, idx});
                } else {
                    sampled2d_invalid[comb.image_var] = true;
                }
            }
        }
    }

    std::vector<MetalComputeImageLod> lods;
    const auto push_unique = [&](MetalComputeImageLod entry) {
        if (std::ranges::find(lods, entry) == lods.end()) lods.push_back(std::move(entry));
    };

    // Resolve storage image accesses per descriptor (preserving existing storage masks and fallbacks).
    if (!storage_global_invalid) {
        std::unordered_map<Id, std::vector<MetalComputeImageLod>> pending_storage;
        for (const auto& [owner, idx] : storage_accesses) {
            if (storage_invalid[owner]) continue;
            const auto& ins = module.instructions[idx];
            const auto w = ins.words;
            const bool write = ins.Op() == SpvOpImageWrite;
            const std::size_t operands = write ? 4 : 5;
            if (w.size() < operands) {
                storage_invalid[owner] = true;
                continue;
            }
            const auto& desc = descriptors[owner];
            MetalComputeImageLod access{*desc.set, *desc.binding, 0, false, write, std::nullopt, 0, false, {}};
            if (write && !queries_image_size && is_storage_array_var[owner]) {
                access.layer = resolve_array_layer(w[2]);
            }
            if (w.size() == operands || (w.size() == operands + 1 && w[operands] == SpvImageOperandsMaskNone)) {
                // Implicit or explicit None image operands: level 0.
            } else if (w.size() == operands + 2 && w[operands] == SpvImageOperandsLodMask) {
                const auto resolved = resolve_storage_lod(w[operands + 1]);
                if (!resolved) {
                    storage_invalid[owner] = true;
                    continue;
                }
                access.level_or_dword = resolved->level_or_dword;
                access.from_flat_buffer = resolved->from_flat_buffer;
            } else {
                storage_invalid[owner] = true;
                continue;
            }
            pending_storage[owner].push_back(std::move(access));
        }
        for (const Id var : storage_vars) {
            if (storage_invalid[var]) continue;
            const auto found = pending_storage.find(var);
            if (found == pending_storage.end()) continue;
            for (auto& access : found->second) push_unique(std::move(access));
        }
    }

    if (coverages && single_compute_entry && function_count == 1 && !storage_global_invalid) {
        std::unordered_map<Id, std::vector<std::size_t>> writes_by_owner;
        std::unordered_set<Id> read_owners;
        for (const auto& [owner, idx] : storage_accesses) {
            if (module.instructions[idx].Op() == SpvOpImageWrite) {
                writes_by_owner[owner].push_back(idx);
            } else {
                read_owners.insert(owner);
            }
        }
        for (const Id owner : storage_vars) {
            if (storage_invalid[owner] || read_owners.contains(owner)) continue;
            const auto found = writes_by_owner.find(owner);
            if (found == writes_by_owner.end() || found->second.empty()) continue;
            const auto* type = module.definitions[storage_image_type[owner]];
            const bool is_2d = type && type->words[3] == SpvDim2D && type->words[5] == 0;
            const bool is_3d_or_array = type &&
                ((type->words[3] == SpvDim3D && type->words[5] == 0) ||
                 (type->words[3] == SpvDim2D && type->words[5] == 1) ||
                 (type->words[3] == SpvDimCube));
            if (!type || (!is_2d && !is_3d_or_array) ||
                type->words[4] != 0 || type->words[6] != 0) continue;
            std::optional<MetalComputeImageCoverage> proved;
            int prove_fail_reason = 0;
            if (found->second.size() == 1) {
                proved = ProveImageStore(module, entry_function, workgroup_id, found->second.front(),
                                         *descriptors[owner].set, *descriptors[owner].binding,
                                         is_3d_or_array ? 3u : 2u, read_bound_word, &prove_fail_reason);
            }
            if (!proved && is_3d_or_array) {
                proved = ProveZLoop3DImageStores(module, entry_function, workgroup_id, found->second,
                                                 *descriptors[owner].set, *descriptors[owner].binding, read_flat_dword);
            }
            if (!proved && is_2d) {
                proved = Prove2DMultiPixelImageStores(module, entry_function, workgroup_id, found->second,
                                                      *descriptors[owner].set, *descriptors[owner].binding);
            }
            if (!proved && is_2d) {
                proved = Prove2DHalfResLeaderStores(module, entry_function, workgroup_id, found->second,
                                                    *descriptors[owner].set, *descriptors[owner].binding);
            }
            if (!proved && type->words[3] == SpvDim2D) {
                proved = Prove2DLocalZPyramidStores(module, entry_function, found->second,
                                                    *descriptors[owner].set, *descriptors[owner].binding);
            }
            if (proved && !stage.bind_shadgt_aux_data) {
                bool needs_aux = proved->required_image_bits != std::array<std::uint32_t, 2>{};
                const auto check_src = [&](const std::optional<MetalComputeBoundSource>& s) {
                    if (s && s->required_buffer_bits != std::array<std::uint32_t, 2>{}) needs_aux = true;
                };
                check_src(proved->z_offset);
                for (const auto& s : proved->dynamic_inclusive_bounds) check_src(s);
                for (const auto& s : proved->dynamic_exclusive_bounds) check_src(s);
                if (needs_aux) proved.reset();
            }
            if (proved) coverages->push_back(*proved);
            else if (LivePerfEnabled() &&
                     (stage.program.orb_hash.value_or(0) == 0xd8de7377ull ||
                      stage.program.orb_hash.value_or(0) == 0xeaa446aeull)) {
                static std::uint32_t s_pf = 0;
                if (s_pf < 8) {
                    ++s_pf;
                    const auto& st = module.instructions[found->second.front()];
                    const auto* cd = st.words.size() > 2 && st.words[2] < module.definitions.size()
                                         ? module.definitions[st.words[2]] : nullptr;
                    std::fprintf(stderr, "[live-prove-fail] hash=%#llx dim=%u arr=%u nstores=%zu coord_op=%u reason=%d\n",
                                 static_cast<unsigned long long>(stage.program.orb_hash.value_or(0)),
                                 type->words[3], type->words[5],
                                 found->second.size(), cd ? cd->Op() : 0u, prove_fail_reason);
                }
            }
        }
    }

    // Resolve sampled 2D OpImageFetch accesses per descriptor.
    std::unordered_map<Id, std::vector<MetalComputeImageLod>> pending_sampled;
    for (const auto& [owner, idx] : sampled2d_fetches) {
        if (sampled2d_invalid[owner]) continue;
        const auto& ins = module.instructions[idx];
        const auto w = ins.words;
        if (w.size() < 5) {
            sampled2d_invalid[owner] = true;
            continue;
        }
        ResolvedLod resolved{0, false, 0};
        if (w.size() == 5) {
            // Implicit level 0.
        } else if (w.size() == 6 && w[5] == SpvImageOperandsMaskNone) {
            // Explicit None image operands: level 0.
        } else if (w.size() == 7 && w[5] == SpvImageOperandsLodMask) {
            const auto parsed = resolve_sampled_lod(w[6]);
            if (!parsed) {
                sampled2d_invalid[owner] = true;
                continue;
            }
            resolved = *parsed;
        } else {
            sampled2d_invalid[owner] = true;
            continue;
        }
        const auto& desc = descriptors[owner];
        std::optional<MetalComputeLayerIndex> layer;
        if (module.definitions[sampled2d_image_type[owner]]->words[5]) {
            layer = resolve_array_layer(w[4]);
            if (!layer) {
                sampled2d_invalid[owner] = true;
                continue;
            }
        }
        std::vector<MetalComputeFlatCondition> conditions;
        const Id blk = instruction_block[idx];
        if (blk && block_reachable[blk]) conditions = block_conditions[blk];
        pending_sampled[owner].push_back(MetalComputeImageLod{
            *desc.set,
            *desc.binding,
            resolved.level_or_dword,
            resolved.from_flat_buffer,
            false,
            layer,
            resolved.level_offset,
            true,
            std::move(conditions),
        });
    }
    const auto resolve_explicit_float_lod = [&](Id id, float& out_f, ResolvedLod& out_int,
                                                bool& out_from_flat) -> bool {
        out_from_flat = false;
        const auto* def = module.definitions[id];
        if (!def) return false;
        if (def->Op() == SpvOpConstantNull) {
            const auto* ty = module.Definition(def->type, SpvOpTypeFloat);
            if (ty && ty->words.size() == 3 && ty->words[2] == 32) {
                out_f = 0.0f;
                return true;
            }
            return false;
        }
        if (def->Op() == SpvOpConstant && def->words.size() == 4) {
            const auto* ty = module.Definition(def->type, SpvOpTypeFloat);
            if (ty && ty->words.size() == 3 && ty->words[2] == 32) {
                std::memcpy(&out_f, &def->words[3], sizeof(out_f));
                return std::isfinite(out_f);
            }
            return false;
        }
        if ((def->Op() == SpvOpConvertUToF || def->Op() == SpvOpConvertSToF) && def->words.size() == 4) {
            if (const auto parsed = resolve_sampled_lod(def->words[3])) {
                if (!parsed->from_flat_buffer) {
                    out_f = static_cast<float>(std::int64_t{parsed->level_or_dword} +
                                               std::int64_t{parsed->level_offset});
                    return std::isfinite(out_f);
                }
                out_int = *parsed;
                out_from_flat = true;
                return true;
            }
        }
        return false;
    };
    for (const auto& entry : sampled2d_explicit_samples) {
        const Id owner = entry.image_var;
        if (sampled2d_invalid[owner]) continue;
        const auto& ins = module.instructions[entry.idx];
        const auto w = ins.words;
        // OpImageSampleExplicitLod: [0]=op [1]=type [2]=res [3]=sampled_img [4]=coord [5]=operands [6]=lod
        constexpr std::uint32_t kAllowedOps =
            SpvImageOperandsLodMask | SpvImageOperandsConstOffsetMask | SpvImageOperandsOffsetMask;
        if (w.size() < 7 || (w[5] & SpvImageOperandsLodMask) == 0 || (w[5] & ~kAllowedOps) != 0) {
            sampled2d_invalid[owner] = true;
            continue;
        }
        float lod_f = 0.0f;
        ResolvedLod int_lod{0, false, 0};
        bool from_flat = false;
        if (!resolve_explicit_float_lod(w[6], lod_f, int_lod, from_flat)) {
            sampled2d_invalid[owner] = true;
            continue;
        }
        const auto& desc = descriptors[owner];
        const auto& sdesc = descriptors[entry.sampler_var];
        if (!sdesc.set || !sdesc.binding) {
            sampled2d_invalid[owner] = true;
            continue;
        }
        std::vector<MetalComputeFlatCondition> conditions;
        const Id blk = instruction_block[entry.idx];
        if (blk && block_reachable[blk]) conditions = block_conditions[blk];
        pending_sampled[owner].push_back(MetalComputeImageLod{
            *desc.set,
            *desc.binding,
            from_flat ? int_lod.level_or_dword : 0u,
            from_flat,
            false,
            std::nullopt,
            from_flat ? int_lod.level_offset : 0,
            true,
            std::move(conditions),
            true,
            *sdesc.set,
            *sdesc.binding,
            lod_f,
        });
    }
    for (const Id var : sampled2d_vars) {
        if (sampled2d_invalid[var]) continue;
        const auto found = pending_sampled.find(var);
        if (found == pending_sampled.end() || found->second.empty()) continue;
        for (auto& access : found->second) push_unique(std::move(access));
    }

    if (lods.empty()) return std::nullopt;
    return lods;
}

namespace {

struct ParsedVertexVal {
    std::uint8_t n = 0;
    std::array<std::uint32_t, 4> u{};
    bool known() const { return n > 0; }
    float f(unsigned i) const { float v; std::memcpy(&v, &u[i], 4); return v; }
    static ParsedVertexVal ScalarU(std::uint32_t x) { return ParsedVertexVal{1, {x, 0, 0, 0}}; }
};

struct ParsedVertexSsboVar {
    std::uint32_t set;
    std::uint32_t binding;
    spirv::Id pointee_type;
};

struct ParsedVertexProgram {
    std::vector<std::uint32_t> spirv_copy;
    spirv::Module vm;
    spirv::Id entry_fn = 0;
    spirv::Id vertex_index_var = 0;
    spirv::Id instance_index_var = 0;
    spirv::Id base_vertex_var = 0;
    spirv::Id base_instance_var = 0;
    spirv::Id position_var = 0;
    spirv::Id push_var = 0;
    spirv::Id push_struct_type = 0;
    spirv::Id glsl_ext_id = 0;
    spirv::Id first_blk = 0;
    std::optional<std::uint32_t> position_member;
    std::vector<std::uint32_t> array_stride;
    std::unordered_map<spirv::Id, std::unordered_map<std::uint32_t, std::uint32_t>> member_offsets;
    std::unordered_map<spirv::Id, ParsedVertexSsboVar> ssbo_vars;
    std::vector<std::size_t> blk_start;
    std::vector<std::size_t> blk_end;
    std::vector<ParsedVertexVal> const_vals;
    bool has_ssbo_or_push = false;
};

std::shared_ptr<ParsedVertexProgram> ParseVertexFullscreenProgram(std::span<const std::uint32_t> vertex_spirv) {
    using namespace spirv;
    constexpr std::size_t kMaxWords = 1048576;
    constexpr std::uint32_t kMaxBound = 262144;
    if (vertex_spirv.size() < 5 || vertex_spirv.size() > kMaxWords ||
        vertex_spirv[0] != SpvMagicNumber || vertex_spirv[3] == 0 || vertex_spirv[3] > kMaxBound) {
        return nullptr;
    }
    auto p = std::make_shared<ParsedVertexProgram>();
    p->spirv_copy.assign(vertex_spirv.begin(), vertex_spirv.end());
    p->vm = Module{p->spirv_copy, {}, std::vector<const Instruction*>(p->spirv_copy[3])};
    if (!p->vm.Parse()) return nullptr;
    auto& vm = p->vm;

    const std::size_t bound = vm.definitions.size();
    std::vector<Id> position_struct_types;
    std::vector<std::optional<std::uint32_t>> desc_set(bound), desc_binding(bound);
    p->array_stride.assign(bound, 0);

    for (const auto& ins : vm.instructions) {
        const auto w = ins.words;
        if (ins.Op() == SpvOpLoopMerge || ins.Op() == SpvOpFunctionCall) return nullptr;
        if (ins.Op() == SpvOpEntryPoint && w.size() >= 3 && w[1] == SpvExecutionModelVertex) {
            p->entry_fn = w[2];
        } else if (ins.Op() == SpvOpExtInstImport && w.size() >= 3) {
            if (w[2] == 0x4c534c47u) p->glsl_ext_id = ins.result;
        } else if (ins.Op() == SpvOpDecorate && w.size() == 4) {
            if (w[2] == SpvDecorationBuiltIn) {
                if (w[3] == SpvBuiltInVertexIndex || w[3] == SpvBuiltInVertexId) p->vertex_index_var = w[1];
                else if (w[3] == SpvBuiltInInstanceIndex || w[3] == SpvBuiltInInstanceId) p->instance_index_var = w[1];
                else if (w[3] == SpvBuiltInBaseVertex) p->base_vertex_var = w[1];
                else if (w[3] == SpvBuiltInBaseInstance) p->base_instance_var = w[1];
                else if (w[3] == SpvBuiltInPosition) p->position_var = w[1];
            } else if (w[2] == SpvDecorationDescriptorSet) {
                desc_set[w[1]] = w[3];
            } else if (w[2] == SpvDecorationBinding) {
                desc_binding[w[1]] = w[3];
            } else if (w[2] == SpvDecorationArrayStride) {
                p->array_stride[w[1]] = w[3];
            }
        } else if (ins.Op() == SpvOpMemberDecorate && w.size() == 5) {
            if (w[3] == SpvDecorationBuiltIn && w[4] == SpvBuiltInPosition) {
                position_struct_types.push_back(w[1]);
                p->position_member = w[2];
            } else if (w[3] == SpvDecorationOffset) {
                p->member_offsets[w[1]][w[2]] = w[4];
            }
        } else if (ins.Op() == SpvOpVariable && w.size() >= 4) {
            if (w[3] == SpvStorageClassPushConstant) {
                p->push_var = ins.result;
            } else if (w[3] == SpvStorageClassStorageBuffer || w[3] == SpvStorageClassUniform) {
                p->has_ssbo_or_push = true;
            }
        }
    }
    if (!p->entry_fn || !p->vertex_index_var) return nullptr;
    if (!p->position_var && !position_struct_types.empty()) {
        for (const auto& ins : vm.instructions) {
            if (ins.Op() == SpvOpVariable && ins.words.size() >= 4 && ins.words[3] == SpvStorageClassOutput) {
                const auto* ptr = vm.Definition(ins.type, SpvOpTypePointer);
                if (ptr && ptr->words.size() == 4 &&
                    std::ranges::find(position_struct_types, ptr->words[3]) != position_struct_types.end()) {
                    p->position_var = ins.result;
                    break;
                }
            }
        }
    }
    if (!p->position_var) return nullptr;

    if (p->push_var) {
        if (const auto* ptr = vm.Definition(vm.definitions[p->push_var]->type, SpvOpTypePointer);
            ptr && ptr->words.size() == 4) {
            p->push_struct_type = ptr->words[3];
        }
    }
    for (const auto& ins : vm.instructions) {
        if (ins.Op() == SpvOpVariable && ins.words.size() >= 4 &&
            (ins.words[3] == SpvStorageClassStorageBuffer || ins.words[3] == SpvStorageClassUniform)) {
            if (desc_set[ins.result] && desc_binding[ins.result]) {
                Id pointee = 0;
                if (const auto* ptr = vm.Definition(ins.type, SpvOpTypePointer); ptr && ptr->words.size() == 4) {
                    pointee = ptr->words[3];
                }
                p->ssbo_vars[ins.result] = {*desc_set[ins.result], *desc_binding[ins.result], pointee};
            }
        }
    }

    p->blk_start.assign(bound, 0);
    p->blk_end.assign(bound, 0);
    Id cur_blk = 0;
    bool in_fn = false;
    for (std::size_t i = 0; i < vm.instructions.size(); ++i) {
        const auto& ins = vm.instructions[i];
        if (ins.Op() == SpvOpFunction) {
            in_fn = (ins.result == p->entry_fn);
            continue;
        }
        if (ins.Op() == SpvOpFunctionEnd) {
            if (cur_blk) p->blk_end[cur_blk] = i;
            cur_blk = 0;
            in_fn = false;
            continue;
        }
        if (!in_fn) continue;
        if (ins.Op() == SpvOpLabel) {
            if (cur_blk) p->blk_end[cur_blk] = i;
            cur_blk = ins.result;
            if (!p->first_blk) p->first_blk = cur_blk;
            p->blk_start[cur_blk] = i;
        }
    }
    if (!p->first_blk) return nullptr;

    const auto type_lanes = [&](Id tid) -> std::uint8_t {
        const auto* td = vm.definitions[tid];
        if (!td) return 0;
        if (td->Op() == SpvOpTypeInt || td->Op() == SpvOpTypeFloat || td->Op() == SpvOpTypeBool) return 1;
        if (td->Op() == SpvOpTypeVector && td->words.size() == 4 && td->words[3] <= 4) {
            return static_cast<std::uint8_t>(td->words[3]);
        }
        return 0;
    };

    p->const_vals.resize(bound);
    for (const auto& ins : vm.instructions) {
        const auto w = ins.words;
        if (!ins.result) continue;
        switch (ins.Op()) {
        case SpvOpConstantTrue: p->const_vals[ins.result] = ParsedVertexVal::ScalarU(1u); break;
        case SpvOpConstantFalse: p->const_vals[ins.result] = ParsedVertexVal::ScalarU(0u); break;
        case SpvOpConstantNull: {
            const auto n = type_lanes(ins.type);
            if (n) p->const_vals[ins.result] = ParsedVertexVal{n, {0, 0, 0, 0}};
            break;
        }
        case SpvOpConstant:
            if (w.size() == 4) p->const_vals[ins.result] = ParsedVertexVal::ScalarU(w[3]);
            break;
        case SpvOpConstantComposite: {
            const auto n = type_lanes(ins.type);
            if (n && w.size() == 3u + n) {
                ParsedVertexVal v{n, {}};
                bool ok = true;
                for (unsigned i = 0; i < n; ++i) {
                    if (!p->const_vals[w[3 + i]].known()) { ok = false; break; }
                    v.u[i] = p->const_vals[w[3 + i]].u[0];
                }
                if (ok) p->const_vals[ins.result] = v;
            }
            break;
        }
        default: break;
        }
    }
    return p;
}

void RunVertexFullscreenEval(const ParsedVertexProgram& p,
                             const MetalRasterDynamicBuffers* dynamic,
                             MetalRasterFullscreenProof& out) {
    using namespace spirv;
    using Val = ParsedVertexVal;
    const auto& vm = p.vm;
    const Id vertex_index_var = p.vertex_index_var;
    const Id instance_index_var = p.instance_index_var;
    const Id base_vertex_var = p.base_vertex_var;
    const Id base_instance_var = p.base_instance_var;
    const Id position_var = p.position_var;
    const Id push_var = p.push_var;
    const Id push_struct_type = p.push_struct_type;
    const Id glsl_ext_id = p.glsl_ext_id;
    const Id first_blk = p.first_blk;
    const auto& position_member = p.position_member;
    const auto& array_stride = p.array_stride;
    const auto& member_offsets = p.member_offsets;
    const auto& ssbo_vars = p.ssbo_vars;
    const auto& blk_start = p.blk_start;
    const auto& blk_end = p.blk_end;
    const auto& const_vals = p.const_vals;

    const auto type_lanes = [&](Id tid) -> std::uint8_t {
        const auto* td = vm.definitions[tid];
        if (!td) return 0;
        if (td->Op() == SpvOpTypeInt || td->Op() == SpvOpTypeFloat || td->Op() == SpvOpTypeBool) return 1;
        if (td->Op() == SpvOpTypeVector && td->words.size() == 4 && td->words[3] <= 4) {
            return static_cast<std::uint8_t>(td->words[3]);
        }
        return 0;
    };

    const auto scalar_byte_width = [&](Id tid) -> std::uint32_t {
        const auto* td = vm.definitions[tid];
        if (!td) return 4u;
        if (td->Op() == SpvOpTypeVector && td->words.size() == 4) td = vm.definitions[td->words[2]];
        if (!td) return 4u;
        if ((td->Op() == SpvOpTypeInt || td->Op() == SpvOpTypeFloat) && td->words.size() >= 3) {
            const auto bits = td->words[2];
            if (bits == 8u) return 1u;
            if (bits == 16u) return 2u;
            if (bits == 32u) return 4u;
        }
        return 4u;
    };

    const auto read_push_bytes = [&](std::uint32_t byte_off, std::uint32_t width) -> std::optional<std::uint32_t> {
        if (!dynamic || !dynamic->aux || width == 0 || width > 4 || byte_off + width > sizeof(MetalShadGtAuxData)) {
            return std::nullopt;
        }
        std::uint32_t v = 0;
        std::memcpy(&v, reinterpret_cast<const std::byte*>(dynamic->aux) + byte_off, width);
        return v;
    };

    const auto read_ssbo_bytes = [&](std::uint32_t set, std::uint32_t binding, std::uint32_t byte_off,
                                     std::uint32_t width) -> std::optional<std::uint32_t> {
        if (!dynamic || !dynamic->read_dword || width == 0 || width > 4) return std::nullopt;
        const std::uint32_t dw_idx = byte_off >> 2;
        const std::uint32_t shift = (byte_off & 3u) * 8u;
        const auto dw0 = dynamic->read_dword(set, binding, dw_idx);
        if (!dw0) return std::nullopt;
        if (shift + width * 8u <= 32u) {
            const std::uint32_t mask = width == 4u ? 0xffffffffu : ((1u << (width * 8u)) - 1u);
            return (*dw0 >> shift) & mask;
        }
        const auto dw1 = dynamic->read_dword(set, binding, dw_idx + 1u);
        if (!dw1) return std::nullopt;
        const std::uint64_t combined = (std::uint64_t{*dw1} << 32) | *dw0;
        const std::uint32_t mask = width == 4u ? 0xffffffffu : ((1u << (width * 8u)) - 1u);
        return static_cast<std::uint32_t>((combined >> shift) & mask);
    };

    const auto step_byte_offset = [&](Id cur_type, std::uint32_t idx, Id& next_type,
                                      std::uint32_t& delta) -> bool {
        const auto* td = vm.definitions[cur_type];
        if (!td) return false;
        if (td->Op() == SpvOpTypeStruct) {
            const auto mo_it = member_offsets.find(cur_type);
            if (mo_it == member_offsets.end()) return false;
            const auto off_it = mo_it->second.find(idx);
            if (off_it == mo_it->second.end() || 2u + idx >= td->words.size()) return false;
            delta = off_it->second;
            next_type = td->words[2u + idx];
            return true;
        }
        if ((td->Op() == SpvOpTypeArray || td->Op() == SpvOpTypeRuntimeArray) && td->words.size() >= 3) {
            next_type = td->words[2];
            const std::uint32_t stride = array_stride[cur_type] ? array_stride[cur_type] : scalar_byte_width(next_type);
            delta = idx * stride;
            return true;
        }
        if (td->Op() == SpvOpTypeVector && td->words.size() == 4) {
            next_type = td->words[2];
            delta = idx * scalar_byte_width(next_type);
            return true;
        }
        return false;
    };

    auto eval_vertex = [&](std::uint32_t vid) -> std::optional<std::array<float, 4>> {
        std::vector<Val> vals = const_vals;
        std::unordered_map<Id, Val> local_vars;
        std::unordered_map<Id, int> pos_ptrs;
        struct SsboPtr { std::uint32_t set; std::uint32_t binding; std::uint32_t byte_off; Id cur_type; };
        struct PushPtr { std::uint32_t byte_off; Id cur_type; };
        std::unordered_map<Id, SsboPtr> ssbo_ptrs;
        std::unordered_map<Id, PushPtr> push_ptrs;
        if (!position_member) pos_ptrs[position_var] = -1;
        std::array<std::optional<float>, 4> pos_out{};

        Id blk = first_blk;
        Id prev_blk = 0;
        for (unsigned steps = 0; steps < 4096 && blk && blk_start[blk] < blk_end[blk]; ++steps) {
            Id next_blk = 0;
            for (std::size_t i = blk_start[blk] + 1; i < blk_end[blk]; ++i) {
                const auto& ins = vm.instructions[i];
                const auto w = ins.words;
                const Id r = ins.result;
                switch (ins.Op()) {
                case SpvOpPhi:
                    for (std::size_t k = 3; k + 1 < w.size(); k += 2) {
                        if (w[k + 1] == prev_blk) { vals[r] = vals[w[k]]; break; }
                    }
                    break;
                case SpvOpArrayLength:
                    if (dynamic && dynamic->buffer_dwords && w.size() == 5) {
                        if (const auto it = ssbo_vars.find(w[3]); it != ssbo_vars.end()) {
                            if (const auto len = dynamic->buffer_dwords(it->second.set, it->second.binding)) {
                                vals[r] = Val::ScalarU(*len);
                            }
                        }
                    }
                    break;
                case SpvOpAccessChain:
                case SpvOpInBoundsAccessChain:
                    if (w.size() >= 5 && w[3] == position_var) {
                        if (position_member) {
                            const auto m = vals[w[4]];
                            if (m.known() && m.u[0] == *position_member) {
                                if (w.size() == 5) pos_ptrs[r] = -1;
                                else if (w.size() == 6 && vals[w[5]].known() && vals[w[5]].u[0] < 4) {
                                    pos_ptrs[r] = static_cast<int>(vals[w[5]].u[0]);
                                }
                            }
                        } else if (w.size() == 5 && vals[w[4]].known() && vals[w[4]].u[0] < 4) {
                            pos_ptrs[r] = static_cast<int>(vals[w[4]].u[0]);
                        }
                    } else if (w.size() == 5 && pos_ptrs.contains(w[3]) && pos_ptrs[w[3]] == -1 &&
                               vals[w[4]].known() && vals[w[4]].u[0] < 4) {
                        pos_ptrs[r] = static_cast<int>(vals[w[4]].u[0]);
                    } else if (dynamic && w.size() >= 5) {
                        auto walk = [&](Id start_type, std::uint32_t start_off,
                                        std::uint32_t& out_off, Id& out_type) -> bool {
                            Id cur = start_type;
                            std::uint32_t off = start_off;
                            for (std::size_t k = 4; k < w.size(); ++k) {
                                if (!vals[w[k]].known()) return false;
                                Id nxt = 0;
                                std::uint32_t delta = 0;
                                if (!step_byte_offset(cur, vals[w[k]].u[0], nxt, delta)) return false;
                                off += delta;
                                cur = nxt;
                            }
                            out_off = off;
                            out_type = cur;
                            return true;
                        };
                        if (push_var && w[3] == push_var && push_struct_type) {
                            std::uint32_t off = 0; Id ct = 0;
                            if (walk(push_struct_type, 0u, off, ct)) push_ptrs[r] = {off, ct};
                        } else if (auto pit = push_ptrs.find(w[3]); pit != push_ptrs.end()) {
                            std::uint32_t off = 0; Id ct = 0;
                            if (walk(pit->second.cur_type, pit->second.byte_off, off, ct)) push_ptrs[r] = {off, ct};
                        } else if (auto sit = ssbo_vars.find(w[3]); sit != ssbo_vars.end() && sit->second.pointee_type) {
                            std::uint32_t off = 0; Id ct = 0;
                            if (walk(sit->second.pointee_type, 0u, off, ct)) {
                                ssbo_ptrs[r] = {sit->second.set, sit->second.binding, off, ct};
                            }
                        } else if (auto spit = ssbo_ptrs.find(w[3]); spit != ssbo_ptrs.end()) {
                            std::uint32_t off = 0; Id ct = 0;
                            if (walk(spit->second.cur_type, spit->second.byte_off, off, ct)) {
                                ssbo_ptrs[r] = {spit->second.set, spit->second.binding, off, ct};
                            }
                        }
                    }
                    break;
                case SpvOpLoad:
                    if (w.size() >= 4) {
                        if (w[3] == vertex_index_var) vals[r] = Val::ScalarU(vid);
                        else if (w[3] == instance_index_var) vals[r] = Val::ScalarU(0u);
                        else if (base_vertex_var && w[3] == base_vertex_var) vals[r] = Val::ScalarU(0u);
                        else if (base_instance_var && w[3] == base_instance_var) vals[r] = Val::ScalarU(0u);
                        else if (auto it = local_vars.find(w[3]); it != local_vars.end()) vals[r] = it->second;
                        else if (auto it = push_ptrs.find(w[3]); it != push_ptrs.end()) {
                            const auto n = type_lanes(ins.type);
                            const auto bw = scalar_byte_width(ins.type);
                            if (n >= 1 && n <= 4) {
                                Val v{n, {}};
                                bool ok = true;
                                for (unsigned c = 0; c < n; ++c) {
                                    const auto dw = read_push_bytes(it->second.byte_off + c * bw, bw);
                                    if (!dw) { ok = false; break; }
                                    v.u[c] = *dw;
                                }
                                if (ok) vals[r] = v;
                            }
                        } else if (auto it = ssbo_ptrs.find(w[3]); it != ssbo_ptrs.end() && dynamic) {
                            const auto n = type_lanes(ins.type);
                            const auto bw = scalar_byte_width(ins.type);
                            if (n >= 1 && n <= 4) {
                                Val v{n, {}};
                                bool ok = true;
                                for (unsigned c = 0; c < n; ++c) {
                                    const auto dw = read_ssbo_bytes(it->second.set, it->second.binding,
                                                                    it->second.byte_off + c * bw, bw);
                                    if (!dw) { ok = false; break; }
                                    v.u[c] = *dw;
                                }
                                if (ok) vals[r] = v;
                            }
                        }
                    }
                    break;
                case SpvOpStore:
                    if (w.size() >= 3) {
                        const Id ptr = w[1];
                        const Val v = vals[w[2]];
                        if (auto it = pos_ptrs.find(ptr); it != pos_ptrs.end()) {
                            if (it->second == -1) {
                                if (v.n == 4) {
                                    for (unsigned c = 0; c < 4; ++c) pos_out[c] = v.f(c);
                                } else {
                                    pos_out = {};
                                }
                            } else if (it->second >= 0 && it->second < 4) {
                                pos_out[static_cast<std::size_t>(it->second)] =
                                    v.known() ? std::optional{v.f(0)} : std::nullopt;
                            }
                        } else {
                            const auto* pd = vm.definitions[ptr];
                            if (pd && pd->Op() == SpvOpVariable && pd->words.size() >= 4 &&
                                pd->words[3] == SpvStorageClassFunction) {
                                local_vars[ptr] = v;
                            }
                        }
                    }
                    break;
                case SpvOpCopyObject:
                case SpvOpBitcast:
                    if (w.size() == 4) vals[r] = vals[w[3]];
                    break;
                case SpvOpCompositeConstruct: {
                    const auto n = type_lanes(ins.type);
                    if (n && w.size() == 3u + n) {
                        Val v{n, {}};
                        bool ok = true;
                        for (unsigned c = 0; c < n; ++c) {
                            if (!vals[w[3 + c]].known()) { ok = false; break; }
                            v.u[c] = vals[w[3 + c]].u[0];
                        }
                        if (ok) vals[r] = v;
                    }
                    break;
                }
                case SpvOpCompositeExtract:
                    if (w.size() == 5 && vals[w[3]].known() && w[4] < vals[w[3]].n) {
                        vals[r] = Val::ScalarU(vals[w[3]].u[w[4]]);
                    }
                    break;
                case SpvOpCompositeInsert:
                    if (w.size() == 6 && vals[w[3]].known() && vals[w[4]].known() && w[5] < vals[w[4]].n) {
                        Val v = vals[w[4]];
                        v.u[w[5]] = vals[w[3]].u[0];
                        vals[r] = v;
                    }
                    break;
                case SpvOpUConvert:
                    if (w.size() == 4 && vals[w[3]].known()) {
                        const auto bw = scalar_byte_width(ins.type);
                        const std::uint32_t mask = bw == 1u ? 0xffu : bw == 2u ? 0xffffu : 0xffffffffu;
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) v.u[c] = vals[w[3]].u[c] & mask;
                        vals[r] = v;
                    }
                    break;
                case SpvOpSConvert:
                    if (w.size() == 4 && vals[w[3]].known()) {
                        const auto src_bw = scalar_byte_width(vm.definitions[w[3]] ? vm.definitions[w[3]]->type : 0);
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) {
                            std::uint32_t x = vals[w[3]].u[c];
                            if (src_bw == 1u) x = static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int8_t>(x)));
                            else if (src_bw == 2u) x = static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int16_t>(x)));
                            v.u[c] = x;
                        }
                        vals[r] = v;
                    }
                    break;
                case SpvOpConvertFToS:
                    if (w.size() == 4 && vals[w[3]].known()) {
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) v.u[c] = static_cast<std::uint32_t>(static_cast<std::int32_t>(vals[w[3]].f(c)));
                        vals[r] = v;
                    }
                    break;
                case SpvOpConvertFToU:
                    if (w.size() == 4 && vals[w[3]].known()) {
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) v.u[c] = static_cast<std::uint32_t>(vals[w[3]].f(c));
                        vals[r] = v;
                    }
                    break;
                case SpvOpVectorTimesScalar:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known()) {
                        Val v{vals[w[3]].n, {}};
                        const float s = vals[w[4]].f(0);
                        for (unsigned c = 0; c < v.n; ++c) {
                            const float res = vals[w[3]].f(c) * s;
                            std::memcpy(&v.u[c], &res, 4);
                        }
                        vals[r] = v;
                    }
                    break;
                case SpvOpDot:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known() && vals[w[3]].n == vals[w[4]].n) {
                        float sum = 0.0f;
                        for (unsigned c = 0; c < vals[w[3]].n; ++c) sum += vals[w[3]].f(c) * vals[w[4]].f(c);
                        std::uint32_t bits = 0;
                        std::memcpy(&bits, &sum, 4);
                        vals[r] = Val::ScalarU(bits);
                    }
                    break;
                case SpvOpBitFieldInsert:
                    if (w.size() == 7 && vals[w[3]].known() && vals[w[4]].known() && vals[w[5]].known() && vals[w[6]].known()) {
                        const std::uint32_t base = vals[w[3]].u[0];
                        const std::uint32_t ins_v = vals[w[4]].u[0];
                        const std::uint32_t off = vals[w[5]].u[0];
                        const std::uint32_t cnt = vals[w[6]].u[0];
                        std::uint32_t res = base;
                        if (cnt > 0 && off < 32) {
                            const std::uint32_t mask = cnt >= 32 ? 0xffffffffu : (((1u << cnt) - 1u) << off);
                            res = (base & ~mask) | ((ins_v << off) & mask);
                        }
                        vals[r] = Val::ScalarU(res);
                    }
                    break;
                case SpvOpUDiv: case SpvOpSDiv: case SpvOpUMod: case SpvOpSRem:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known() && vals[w[3]].n == vals[w[4]].n) {
                        Val v{vals[w[3]].n, {}};
                        bool ok = true;
                        for (unsigned c = 0; c < v.n; ++c) {
                            const std::uint32_t a = vals[w[3]].u[c], b = vals[w[4]].u[c];
                            if (b == 0) { ok = false; break; }
                            const std::int32_t sa = static_cast<std::int32_t>(a), sb = static_cast<std::int32_t>(b);
                            if (ins.Op() == SpvOpUDiv) v.u[c] = a / b;
                            else if (ins.Op() == SpvOpUMod) v.u[c] = a % b;
                            else if (ins.Op() == SpvOpSDiv) v.u[c] = static_cast<std::uint32_t>(sa / sb);
                            else v.u[c] = static_cast<std::uint32_t>(sa % sb);
                        }
                        if (ok) vals[r] = v;
                    }
                    break;
                case SpvOpFOrdEqual: case SpvOpFOrdNotEqual:
                case SpvOpFOrdLessThan: case SpvOpFOrdGreaterThan:
                case SpvOpFOrdLessThanEqual: case SpvOpFOrdGreaterThanEqual:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known()) {
                        const float a = vals[w[3]].f(0), b = vals[w[4]].f(0);
                        bool cond = false;
                        switch (ins.Op()) {
                        case SpvOpFOrdEqual: cond = a == b; break;
                        case SpvOpFOrdNotEqual: cond = a != b; break;
                        case SpvOpFOrdLessThan: cond = a < b; break;
                        case SpvOpFOrdGreaterThan: cond = a > b; break;
                        case SpvOpFOrdLessThanEqual: cond = a <= b; break;
                        case SpvOpFOrdGreaterThanEqual: cond = a >= b; break;
                        default: break;
                        }
                        vals[r] = Val::ScalarU(cond ? 1u : 0u);
                    }
                    break;
                case SpvOpVectorShuffle: {
                    const auto n = type_lanes(ins.type);
                    const Val a = vals[w[3]], b = vals[w[4]];
                    if (n && a.known() && b.known() && w.size() == 5u + n) {
                        Val v{n, {}};
                        bool ok = true;
                        for (unsigned c = 0; c < n; ++c) {
                            const std::uint32_t idx = w[5 + c];
                            if (idx < a.n) v.u[c] = a.u[idx];
                            else if (idx < static_cast<std::uint32_t>(a.n + b.n)) v.u[c] = b.u[idx - a.n];
                            else { ok = false; break; }
                        }
                        if (ok) vals[r] = v;
                    }
                    break;
                }
                case SpvOpConvertSToF:
                    if (w.size() == 4 && vals[w[3]].known()) {
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) {
                            float f = static_cast<float>(static_cast<std::int32_t>(vals[w[3]].u[c]));
                            std::memcpy(&v.u[c], &f, 4);
                        }
                        vals[r] = v;
                    }
                    break;
                case SpvOpConvertUToF:
                    if (w.size() == 4 && vals[w[3]].known()) {
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) {
                            float f = static_cast<float>(vals[w[3]].u[c]);
                            std::memcpy(&v.u[c], &f, 4);
                        }
                        vals[r] = v;
                    }
                    break;
                case SpvOpFNegate:
                    if (w.size() == 4 && vals[w[3]].known()) {
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) {
                            float f = -vals[w[3]].f(c);
                            std::memcpy(&v.u[c], &f, 4);
                        }
                        vals[r] = v;
                    }
                    break;
                case SpvOpFAdd: case SpvOpFSub: case SpvOpFMul: case SpvOpFDiv:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known() && vals[w[3]].n == vals[w[4]].n) {
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) {
                            const float a = vals[w[3]].f(c), b = vals[w[4]].f(c);
                            const float res = ins.Op() == SpvOpFAdd ? a + b
                                            : ins.Op() == SpvOpFSub ? a - b
                                            : ins.Op() == SpvOpFMul ? a * b : a / b;
                            std::memcpy(&v.u[c], &res, 4);
                        }
                        vals[r] = v;
                    }
                    break;
                case SpvOpIAdd: case SpvOpISub: case SpvOpIMul:
                case SpvOpShiftLeftLogical: case SpvOpShiftRightLogical: case SpvOpShiftRightArithmetic:
                case SpvOpBitwiseAnd: case SpvOpBitwiseOr: case SpvOpBitwiseXor:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known() && vals[w[3]].n == vals[w[4]].n) {
                        Val v{vals[w[3]].n, {}};
                        for (unsigned c = 0; c < v.n; ++c) {
                            const std::uint32_t a = vals[w[3]].u[c], b = vals[w[4]].u[c];
                            switch (ins.Op()) {
                            case SpvOpIAdd: v.u[c] = a + b; break;
                            case SpvOpISub: v.u[c] = a - b; break;
                            case SpvOpIMul: v.u[c] = a * b; break;
                            case SpvOpShiftLeftLogical: v.u[c] = a << (b & 31u); break;
                            case SpvOpShiftRightLogical: v.u[c] = a >> (b & 31u); break;
                            case SpvOpShiftRightArithmetic:
                                v.u[c] = static_cast<std::uint32_t>(static_cast<std::int32_t>(a) >> (b & 31u)); break;
                            case SpvOpBitwiseAnd: v.u[c] = a & b; break;
                            case SpvOpBitwiseOr: v.u[c] = a | b; break;
                            case SpvOpBitwiseXor: v.u[c] = a ^ b; break;
                            default: break;
                            }
                        }
                        vals[r] = v;
                    }
                    break;
                case SpvOpBitFieldUExtract:
                case SpvOpBitFieldSExtract:
                    if (w.size() == 6 && vals[w[3]].known() && vals[w[4]].known() && vals[w[5]].known()) {
                        const std::uint32_t base = vals[w[3]].u[0];
                        const std::uint32_t off = vals[w[4]].u[0];
                        const std::uint32_t cnt = vals[w[5]].u[0];
                        std::uint32_t res = 0;
                        if (cnt == 0 || off >= 32) res = 0;
                        else if (cnt >= 32 - off) res = base >> off;
                        else {
                            res = (base >> off) & ((1u << cnt) - 1u);
                            if (ins.Op() == SpvOpBitFieldSExtract && (res & (1u << (cnt - 1u)))) {
                                res |= ~((1u << cnt) - 1u);
                            }
                        }
                        vals[r] = Val::ScalarU(res);
                    }
                    break;
                case SpvOpIEqual: case SpvOpINotEqual:
                case SpvOpULessThan: case SpvOpSLessThan:
                case SpvOpUGreaterThan: case SpvOpSGreaterThan:
                case SpvOpULessThanEqual: case SpvOpSLessThanEqual:
                case SpvOpUGreaterThanEqual: case SpvOpSGreaterThanEqual:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known()) {
                        const std::uint32_t a = vals[w[3]].u[0], b = vals[w[4]].u[0];
                        const std::int32_t sa = static_cast<std::int32_t>(a), sb = static_cast<std::int32_t>(b);
                        bool cond = false;
                        switch (ins.Op()) {
                        case SpvOpIEqual: cond = a == b; break;
                        case SpvOpINotEqual: cond = a != b; break;
                        case SpvOpULessThan: cond = a < b; break;
                        case SpvOpSLessThan: cond = sa < sb; break;
                        case SpvOpUGreaterThan: cond = a > b; break;
                        case SpvOpSGreaterThan: cond = sa > sb; break;
                        case SpvOpULessThanEqual: cond = a <= b; break;
                        case SpvOpSLessThanEqual: cond = sa <= sb; break;
                        case SpvOpUGreaterThanEqual: cond = a >= b; break;
                        case SpvOpSGreaterThanEqual: cond = sa >= sb; break;
                        default: break;
                        }
                        vals[r] = Val::ScalarU(cond ? 1u : 0u);
                    }
                    break;
                case SpvOpLogicalNot:
                    if (w.size() == 4 && vals[w[3]].known()) vals[r] = Val::ScalarU(vals[w[3]].u[0] ? 0u : 1u);
                    break;
                case SpvOpLogicalAnd:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known())
                        vals[r] = Val::ScalarU((vals[w[3]].u[0] && vals[w[4]].u[0]) ? 1u : 0u);
                    break;
                case SpvOpLogicalOr:
                    if (w.size() == 5 && vals[w[3]].known() && vals[w[4]].known())
                        vals[r] = Val::ScalarU((vals[w[3]].u[0] || vals[w[4]].u[0]) ? 1u : 0u);
                    break;
                case SpvOpSelect:
                    if (w.size() == 6 && vals[w[3]].known()) {
                        vals[r] = vals[w[3]].u[0] ? vals[w[4]] : vals[w[5]];
                    }
                    break;
                case SpvOpExtInst:
                    if (glsl_ext_id && w.size() >= 6 && w[3] == glsl_ext_id) {
                        const std::uint32_t ext = w[4];
                        if (ext == 50u && w.size() == 8 && vals[w[5]].known() && vals[w[6]].known() && vals[w[7]].known() &&
                            vals[w[5]].n == vals[w[6]].n && vals[w[5]].n == vals[w[7]].n) {
                            Val v{vals[w[5]].n, {}};
                            for (unsigned c = 0; c < v.n; ++c) {
                                float res = std::fma(vals[w[5]].f(c), vals[w[6]].f(c), vals[w[7]].f(c));
                                std::memcpy(&v.u[c], &res, 4);
                            }
                            vals[r] = v;
                        } else if ((ext == 4u || ext == 8u || ext == 9u) && w.size() == 6 && vals[w[5]].known()) {
                            Val v{vals[w[5]].n, {}};
                            for (unsigned c = 0; c < v.n; ++c) {
                                const float x = vals[w[5]].f(c);
                                const float res = ext == 4u ? std::fabs(x) : ext == 8u ? std::floor(x) : std::trunc(x);
                                std::memcpy(&v.u[c], &res, 4);
                            }
                            vals[r] = v;
                        } else if ((ext == 37u || ext == 40u) && w.size() == 7 &&
                                   vals[w[5]].known() && vals[w[6]].known() && vals[w[5]].n == vals[w[6]].n) {
                            Val v{vals[w[5]].n, {}};
                            for (unsigned c = 0; c < v.n; ++c) {
                                const float a = vals[w[5]].f(c), b = vals[w[6]].f(c);
                                const float res = ext == 37u ? std::fmin(a, b) : std::fmax(a, b);
                                std::memcpy(&v.u[c], &res, 4);
                            }
                            vals[r] = v;
                        } else if ((ext == 38u || ext == 39u || ext == 41u || ext == 42u) && w.size() == 7 &&
                                   vals[w[5]].known() && vals[w[6]].known() && vals[w[5]].n == vals[w[6]].n) {
                            Val v{vals[w[5]].n, {}};
                            for (unsigned c = 0; c < v.n; ++c) {
                                const std::uint32_t a = vals[w[5]].u[c], b = vals[w[6]].u[c];
                                const std::int32_t sa = static_cast<std::int32_t>(a), sb = static_cast<std::int32_t>(b);
                                v.u[c] = ext == 38u ? std::min(a, b)
                                       : ext == 41u ? std::max(a, b)
                                       : ext == 39u ? static_cast<std::uint32_t>(std::min(sa, sb))
                                                    : static_cast<std::uint32_t>(std::max(sa, sb));
                            }
                            vals[r] = v;
                        } else if (ext == 43u && w.size() == 8 && vals[w[5]].known() && vals[w[6]].known() && vals[w[7]].known() &&
                                   vals[w[5]].n == vals[w[6]].n && vals[w[5]].n == vals[w[7]].n) {
                            Val v{vals[w[5]].n, {}};
                            for (unsigned c = 0; c < v.n; ++c) {
                                const float res = std::fmin(std::fmax(vals[w[5]].f(c), vals[w[6]].f(c)), vals[w[7]].f(c));
                                std::memcpy(&v.u[c], &res, 4);
                            }
                            vals[r] = v;
                        } else if (ext == 58u && w.size() == 6 && vals[w[5]].known()) {
                            auto f16_to_f32 = [](std::uint16_t h) -> float {
                                const std::uint32_t sign = (std::uint32_t{h} & 0x8000u) << 16;
                                const std::uint32_t exp = (h >> 10) & 0x1fu;
                                const std::uint32_t mant = h & 0x3ffu;
                                std::uint32_t f = 0;
                                if (exp == 0) {
                                    if (mant == 0) f = sign;
                                    else {
                                        float val = std::ldexp(static_cast<float>(mant), -24);
                                        if (sign) val = -val;
                                        return val;
                                    }
                                } else if (exp == 31) {
                                    f = sign | 0x7f800000u | (mant << 13);
                                } else {
                                    f = sign | ((exp + 112u) << 23) | (mant << 13);
                                }
                                float out_f = 0.0f;
                                std::memcpy(&out_f, &f, 4);
                                return out_f;
                            };
                            const std::uint32_t packed = vals[w[5]].u[0];
                            float f0 = f16_to_f32(static_cast<std::uint16_t>(packed & 0xffffu));
                            float f1 = f16_to_f32(static_cast<std::uint16_t>(packed >> 16));
                            Val v{2, {}};
                            std::memcpy(&v.u[0], &f0, 4);
                            std::memcpy(&v.u[1], &f1, 4);
                            vals[r] = v;
                        }
                    }
                    break;
                case SpvOpBranch:
                    if (w.size() == 2) next_blk = w[1];
                    break;
                case SpvOpBranchConditional:
                    if (w.size() >= 4 && vals[w[1]].known()) next_blk = vals[w[1]].u[0] ? w[2] : w[3];
                    break;
                case SpvOpReturn:
                    next_blk = 0;
                    break;
                default: break;
                }
            }
            prev_blk = blk;
            blk = next_blk;
        }
        if (pos_out[0] && pos_out[1] && pos_out[2] && pos_out[3]) {
            return std::array<float, 4>{*pos_out[0], *pos_out[1], *pos_out[2], *pos_out[3]};
        }
        return std::nullopt;
    };

    const auto to_ndc = [](const std::array<float, 4>& p) -> std::optional<std::array<float, 2>> {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) || !std::isfinite(p[3]) || p[3] <= 0.0f) {
            return std::nullopt;
        }
        const float z = p[2] / p[3];
        if (z < -1e-4f || z > 1.0001f) return std::nullopt;
        return std::array<float, 2>{p[0] / p[3], p[1] / p[3]};
    };
    const auto cross2 = [](std::array<float, 2> a, std::array<float, 2> b, std::array<float, 2> c) {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    const auto tri_contains = [&](std::array<float, 2> a, std::array<float, 2> b, std::array<float, 2> c,
                                  std::array<float, 2> p) {
        const float area = cross2(a, b, c);
        if (std::abs(area) < 1e-4f) return false;
        const float s = area > 0.0f ? 1.0f : -1.0f;
        return cross2(a, b, p) * s >= -1e-4f && cross2(b, c, p) * s >= -1e-4f && cross2(c, a, p) * s >= -1e-4f;
    };
    constexpr std::array<std::array<float, 2>, 4> kCorners{{{-1.f, -1.f}, {1.f, -1.f}, {-1.f, 1.f}, {1.f, 1.f}}};

    const std::uint32_t first_vtx = dynamic ? dynamic->first_vertex : 0u;
    const auto v0 = eval_vertex(first_vtx + 0);
    const auto v1 = eval_vertex(first_vtx + 1);
    const auto v2 = eval_vertex(first_vtx + 2);
    const auto v3 = eval_vertex(first_vtx + 3);
    out.debug_verts = {v0, v1, v2, v3};
    if (v0 && v1 && v2) {
        const auto p0 = to_ndc(*v0), p1 = to_ndc(*v1), p2 = to_ndc(*v2);
        if (p0 && p1 && p2) {
            const float area = cross2(*p0, *p1, *p2);
            if (std::abs(area) >= 3.99f &&
                std::ranges::all_of(kCorners, [&](auto c) { return tri_contains(*p0, *p1, *p2, c); })) {
                out.covers_triangle3 = true;
                out.triangle3_ccw = area > 0.0f;
            }
            if (v3) {
                if (const auto p3 = to_ndc(*v3)) {
                    const float a1 = cross2(*p0, *p1, *p2);
                    const float a2 = cross2(*p2, *p1, *p3);
                    if (a1 * a2 > 0.0f && std::abs(a1) + std::abs(a2) >= 3.99f &&
                        std::ranges::all_of(kCorners, [&](auto c) {
                            return tri_contains(*p0, *p1, *p2, c) || tri_contains(*p2, *p1, *p3, c);
                        })) {
                        out.covers_strip4 = true;
                        out.strip4_ccw = a1 > 0.0f;
                    }
                    const float f2 = cross2(*p0, *p2, *p3);
                    if (a1 * f2 > 0.0f && std::abs(a1) + std::abs(f2) >= 3.99f &&
                        std::ranges::all_of(kCorners, [&](auto c) {
                            return tri_contains(*p0, *p1, *p2, c) || tri_contains(*p0, *p2, *p3, c);
                        })) {
                        out.covers_fan4 = true;
                        out.fan4_ccw = a1 > 0.0f;
                    }
                }
            }
        }
    }
}

} // namespace

MetalRasterFullscreenProof AnalyzeRasterFullscreenProgram(
    std::span<const std::uint32_t> vertex_spirv,
    std::span<const std::uint32_t> fragment_spirv,
    const MetalRasterDynamicBuffers* dynamic) {
    MetalRasterFullscreenProof out{};
    using namespace spirv;
    constexpr std::size_t kMaxWords = 1048576;
    constexpr std::uint32_t kMaxBound = 262144;

    if (fragment_spirv.size() >= 5 && fragment_spirv.size() <= kMaxWords &&
        fragment_spirv[0] == SpvMagicNumber && fragment_spirv[3] > 0 && fragment_spirv[3] <= kMaxBound) {
        Module fm{fragment_spirv, {}, std::vector<const Instruction*>(fragment_spirv[3])};
        if (fm.Parse()) {
            const std::size_t bound = fm.definitions.size();
            std::vector<std::optional<std::uint32_t>> locations(bound);
            std::vector<bool> is_output_var(bound, false);
            bool has_discard = false;
            std::uint32_t written = 0;
            for (const auto& ins : fm.instructions) {
                const auto w = ins.words;
                if (ins.Op() == SpvOpKill || ins.Op() == SpvOpDemoteToHelperInvocation ||
                    ins.Op() == SpvOpTerminateInvocation) {
                    has_discard = true;
                } else if (ins.Op() == SpvOpDecorate && w.size() == 4 && w[2] == SpvDecorationLocation) {
                    locations[w[1]] = w[3];
                } else if (ins.Op() == SpvOpVariable && w.size() >= 4 && w[3] == SpvStorageClassOutput) {
                    is_output_var[ins.result] = true;
                }
            }
            for (const auto& ins : fm.instructions) {
                if (ins.Op() != SpvOpStore || ins.words.size() < 3) continue;
                Id ptr = ins.words[1];
                for (unsigned d = 0; d < 4; ++d) {
                    const auto* def = fm.definitions[ptr];
                    if (!def) break;
                    if (def->Op() == SpvOpAccessChain && def->words.size() >= 4) {
                        ptr = def->words[3];
                    } else if (def->Op() == SpvOpCopyObject && def->words.size() >= 4) {
                        ptr = def->words[3];
                    } else {
                        break;
                    }
                }
                if (ptr < bound && is_output_var[ptr] && locations[ptr] && *locations[ptr] < 8) {
                    written |= 1u << *locations[ptr];
                }
            }
            out.fragment_has_discard = has_discard;
            out.fragment_written_locations = written;
        }
    }

    auto parsed = ParseVertexFullscreenProgram(vertex_spirv);
    if (!parsed) return out;
    if (!dynamic && parsed->has_ssbo_or_push && !parsed->ssbo_vars.empty()) {
        out.uses_dynamic_buffers = true;
        out.cached_vertex_program = parsed;
    }
    RunVertexFullscreenEval(*parsed, dynamic, out);
    return out;
}

MetalRasterFullscreenProof EvaluateRasterFullscreenDynamic(
    const MetalRasterFullscreenProof& base_proof,
    const MetalRasterDynamicBuffers& dynamic) {
    MetalRasterFullscreenProof out{};
    out.fragment_has_discard = base_proof.fragment_has_discard;
    out.fragment_written_locations = base_proof.fragment_written_locations;
    const auto* parsed = static_cast<const ParsedVertexProgram*>(base_proof.cached_vertex_program.get());
    if (!parsed) return out;
    RunVertexFullscreenEval(*parsed, &dynamic, out);
    return out;
}

static std::vector<MetalGraphicsImageSampleUsage> AnalyzeGraphicsImageSampleUsage(
    std::span<const std::uint32_t> spirv) {
    using namespace spirv;
    std::vector<MetalGraphicsImageSampleUsage> result;
    constexpr std::uint32_t kMaxBound = 1u << 20;
    if (spirv.size() < 5 || spirv[0] != SpvMagicNumber || spirv[3] == 0 || spirv[3] > kMaxBound) {
        return result;
    }
    Module module{spirv, {}, std::vector<const Instruction*>(spirv[3])};
    if (!module.Parse()) return result;

    const std::size_t bound = module.definitions.size();
    struct Desc {
        std::optional<std::uint32_t> set;
        std::optional<std::uint32_t> binding;
        std::optional<std::uint32_t> location;
    };
    std::vector<Desc> descriptors(bound);
    std::vector<bool> is_nonwritable(bound, false);
    for (const auto& ins : module.instructions) {
        if (ins.Op() != SpvOpDecorate) continue;
        if (ins.words.size() == 3 && ins.words[2] == SpvDecorationNonWritable && ins.words[1] < bound) {
            is_nonwritable[ins.words[1]] = true;
            continue;
        }
        if (ins.words.size() != 4) continue;
        const Id target = ins.words[1];
        if (target >= bound) continue;
        if (ins.words[2] == SpvDecorationDescriptorSet) descriptors[target].set = ins.words[3];
        else if (ins.words[2] == SpvDecorationBinding) descriptors[target].binding = ins.words[3];
        else if (ins.words[2] == SpvDecorationLocation) descriptors[target].location = ins.words[3];
    }

    // Identify sampled image variables (UniformConstant pointer to OpTypeImage with Sampled==1)
    // and sampler variables (UniformConstant pointer to OpTypeSampler).
    std::vector<std::size_t> img_var_to_idx(bound, std::size_t(-1));
    std::vector<bool> is_sampler_var(bound, false);
    for (const auto& ins : module.instructions) {
        if (ins.Op() != SpvOpVariable || ins.words.size() < 4) continue;
        if (ins.words[3] != SpvStorageClassUniformConstant) continue;
        const Id var = ins.result;
        if (var >= bound || !descriptors[var].set || !descriptors[var].binding) continue;
        const auto* ptr_ty = module.Definition(ins.type, SpvOpTypePointer);
        if (!ptr_ty || ptr_ty->words.size() < 4) continue;
        const auto* pointee = module.definitions[ptr_ty->words[3]];
        if (!pointee) continue;
        if (pointee->Op() == SpvOpTypeImage && pointee->words.size() >= 9 && pointee->words[7] == 1) {
            img_var_to_idx[var] = result.size();
            MetalGraphicsImageSampleUsage entry{};
            entry.descriptor_set = *descriptors[var].set;
            entry.descriptor_binding = *descriptors[var].binding;
            result.push_back(std::move(entry));
        } else if (pointee->Op() == SpvOpTypeSampler) {
            is_sampler_var[var] = true;
        }
    }
    if (result.empty()) return result;

    const auto const_u32 = [&](Id id) -> std::optional<std::uint32_t> {
        if (const auto* nul = module.Definition(id, SpvOpConstantNull)) {
            const auto* ty = module.Definition(nul->type, SpvOpTypeInt);
            if (ty && ty->words.size() == 4 && ty->words[2] == 32) return 0u;
            return std::nullopt;
        }
        const auto* def = module.Definition(id, SpvOpConstant);
        if (!def || def->words.size() != 4) return std::nullopt;
        const auto* ty = module.Definition(def->type, SpvOpTypeInt);
        if (!ty || ty->words.size() != 4 || ty->words[2] != 32) return std::nullopt;
        return def->words[3];
    };
    const auto const_f32 = [&](Id id) -> std::optional<float> {
        if (const auto* nul = module.Definition(id, SpvOpConstantNull)) {
            const auto* ty = module.Definition(nul->type, SpvOpTypeFloat);
            if (ty && ty->words.size() == 3 && ty->words[2] == 32) return 0.0f;
            return std::nullopt;
        }
        const auto* def = module.Definition(id, SpvOpConstant);
        if (!def || def->words.size() != 4) return std::nullopt;
        const auto* ty = module.Definition(def->type, SpvOpTypeFloat);
        if (!ty || ty->words.size() != 3 || ty->words[2] != 32) return std::nullopt;
        float v = 0.0f;
        std::memcpy(&v, &def->words[3], sizeof(v));
        return v;
    };

    std::vector<Id> img_val_owner(bound, 0);
    std::vector<Id> samp_val_owner(bound, 0);
    std::vector<std::pair<Id, Id>> sampled_img_owner(bound, {0, 0});
    bool complete_sampler_pairs = true;

    for (const auto& ins : module.instructions) {
        const auto op = ins.Op();
        const auto w = ins.words;
        if (op == SpvOpLoad && w.size() >= 4 && ins.result < bound) {
            const Id ptr = w[3];
            if (ptr < bound) {
                if (img_var_to_idx[ptr] != std::size_t(-1)) img_val_owner[ins.result] = ptr;
                else if (is_sampler_var[ptr]) samp_val_owner[ins.result] = ptr;
            }
        } else if (op == SpvOpCopyObject && w.size() >= 4 && ins.result < bound) {
            const Id src = w[3];
            if (src < bound) {
                if (img_val_owner[src]) img_val_owner[ins.result] = img_val_owner[src];
                if (samp_val_owner[src]) samp_val_owner[ins.result] = samp_val_owner[src];
                if (sampled_img_owner[src].first) sampled_img_owner[ins.result] = sampled_img_owner[src];
            }
        } else if (op == SpvOpImage && w.size() >= 4 && ins.result < bound) {
            const Id src = w[3];
            if (src < bound && sampled_img_owner[src].first) {
                img_val_owner[ins.result] = sampled_img_owner[src].first;
            }
        } else if (op == SpvOpSampledImage && w.size() >= 5 && ins.result < bound) {
            const Id img_id = w[3];
            const Id samp_id = w[4];
            const Id img_var = img_id < bound ? img_val_owner[img_id] : 0;
            const Id samp_var = samp_id < bound ? samp_val_owner[samp_id] : 0;
            if (img_var && samp_var) {
                sampled_img_owner[ins.result] = {img_var, samp_var};
                const auto& desc = descriptors[samp_var];
                auto& pairs = result[img_var_to_idx[img_var]].paired_samplers;
                if (*desc.set == 0 && *desc.binding < pairs.size()) pairs.set(*desc.binding);
            } else {
                // A sampler shared with an unresolved image cannot safely
                // change addressing for just one of its uses.
                complete_sampler_pairs = false;
                if (!img_var) continue;
                auto& u = result[img_var_to_idx[img_var]];
                u.unknown_lod = true;
                u.unknown_op = op;
                u.unknown_op_idx = 4;
            }
        }
    }
    if (!complete_sampler_pairs) {
        for (auto& usage : result) usage.paired_samplers.reset();
    }

    // Helper to resolve a dynamic float/int LOD loaded from an immutable UBO/SSBO buffer.
    struct BufVarInfo {
        bool valid = false;
        bool readonly = false;
        std::uint32_t set = 0;
        std::uint32_t binding = 0;
        std::uint32_t elem_stride = 0;
        bool is_vec = false;
        MetalGraphicsDynamicLod::Kind elem_kind = MetalGraphicsDynamicLod::Kind::Float32;
    };
    std::vector<BufVarInfo> buf_vars(bound);
    for (const auto& ins : module.instructions) {
        if (ins.Op() != SpvOpVariable || ins.words.size() < 4) continue;
        const auto sc = ins.words[3];
        if (sc != SpvStorageClassUniform && sc != SpvStorageClassStorageBuffer) continue;
        const Id var = ins.result;
        if (var >= bound || !descriptors[var].set || !descriptors[var].binding) continue;
        const auto* ptr_ty = module.Definition(ins.type, SpvOpTypePointer);
        if (!ptr_ty || ptr_ty->words.size() < 4) continue;
        const auto* st_ty = module.Definition(ptr_ty->words[3], SpvOpTypeStruct);
        if (!st_ty || st_ty->words.size() < 3 || st_ty->words[2] >= bound) continue;
        const auto* arr_ty = module.definitions[st_ty->words[2]];
        if (!arr_ty || (arr_ty->Op() != SpvOpTypeRuntimeArray && arr_ty->Op() != SpvOpTypeArray) ||
            arr_ty->words.size() < 3 || arr_ty->words[2] >= bound) continue;
        const auto* elem_ty = module.definitions[arr_ty->words[2]];
        if (!elem_ty) continue;
        BufVarInfo info{};
        info.readonly = (sc == SpvStorageClassUniform) || is_nonwritable[var];
        info.set = *descriptors[var].set;
        info.binding = *descriptors[var].binding;
        if (elem_ty->Op() == SpvOpTypeFloat && elem_ty->words.size() == 3 && elem_ty->words[2] == 32) {
            info.valid = true; info.elem_stride = 4; info.elem_kind = MetalGraphicsDynamicLod::Kind::Float32;
        } else if (elem_ty->Op() == SpvOpTypeInt && elem_ty->words.size() == 4 && elem_ty->words[2] == 32) {
            info.valid = true; info.elem_stride = 4;
            info.elem_kind = elem_ty->words[3] ? MetalGraphicsDynamicLod::Kind::Sint32
                                               : MetalGraphicsDynamicLod::Kind::Uint32;
        } else if (elem_ty->Op() == SpvOpTypeVector && elem_ty->words.size() == 4 && elem_ty->words[3] == 4 &&
                   elem_ty->words[2] < bound) {
            const auto* comp_ty = module.definitions[elem_ty->words[2]];
            if (comp_ty && comp_ty->Op() == SpvOpTypeFloat && comp_ty->words.size() == 3 && comp_ty->words[2] == 32) {
                info.valid = true; info.elem_stride = 16; info.is_vec = true;
                info.elem_kind = MetalGraphicsDynamicLod::Kind::Float32;
            } else if (comp_ty && comp_ty->Op() == SpvOpTypeInt && comp_ty->words.size() == 4 && comp_ty->words[2] == 32) {
                info.valid = true; info.elem_stride = 16; info.is_vec = true;
                info.elem_kind = comp_ty->words[3] ? MetalGraphicsDynamicLod::Kind::Sint32
                                                   : MetalGraphicsDynamicLod::Kind::Uint32;
            }
        }
        if (info.valid) buf_vars[var] = info;
    }

    const auto resolve_dynamic_lod = [&](Id lod_id, Id samp_var, std::uint32_t* fail_op_out,
                                         std::optional<MetalGraphicsInputLod>* input_lod_out = nullptr)
        -> std::optional<MetalGraphicsDynamicLod> {
        float scale = 1.0f;
        float bias = 0.0f;
        float clamp_min = -1e30f;
        float clamp_max = 1e30f;
        bool has_clamp = false;
        auto round_op = MetalGraphicsDynamicLod::RoundOp::None;
        std::optional<MetalGraphicsDynamicLod::Kind> cast_kind;
        std::optional<std::uint32_t> vec_comp;
        Id cur = lod_id;
        auto fail_at = [&](const spirv::Instruction* d) -> std::optional<MetalGraphicsDynamicLod> {
            if (fail_op_out && d) {
                *fail_op_out = (d->Op() == SpvOpExtInst && d->words.size() >= 6)
                    ? ((d->words[4] << 16) | d->Op()) : d->Op();
            }
            return std::nullopt;
        };
        for (int depth = 0; depth < 16 && cur < bound; ++depth) {
            const auto* def = module.definitions[cur];
            if (!def) return std::nullopt;
            const auto dop = def->Op();
            if (dop == SpvOpCopyObject && def->words.size() >= 4) {
                cur = def->words[3];
            } else if (dop == SpvOpBitcast && def->words.size() >= 4) {
                if (!cast_kind) cast_kind = MetalGraphicsDynamicLod::Kind::Float32;
                cur = def->words[3];
            } else if (dop == SpvOpConvertUToF && def->words.size() >= 4) {
                cast_kind = MetalGraphicsDynamicLod::Kind::Uint32;
                cur = def->words[3];
            } else if (dop == SpvOpConvertSToF && def->words.size() >= 4) {
                cast_kind = MetalGraphicsDynamicLod::Kind::Sint32;
                cur = def->words[3];
            } else if (dop == SpvOpCompositeExtract && def->words.size() == 5 && !vec_comp) {
                vec_comp = def->words[4];
                cur = def->words[3];
            } else if (dop == SpvOpFAdd && def->words.size() == 5) {
                if (const auto c = const_f32(def->words[3]); c && std::isfinite(*c)) {
                    bias += scale * (*c); cur = def->words[4];
                } else if (const auto c2 = const_f32(def->words[4]); c2 && std::isfinite(*c2)) {
                    bias += scale * (*c2); cur = def->words[3];
                } else {
                    return fail_at(def);
                }
            } else if (dop == SpvOpFSub && def->words.size() == 5) {
                if (const auto c2 = const_f32(def->words[4]); c2 && std::isfinite(*c2)) {
                    bias -= scale * (*c2); cur = def->words[3];
                } else {
                    return fail_at(def);
                }
            } else if (dop == SpvOpFMul && def->words.size() == 5 && !has_clamp &&
                       round_op == MetalGraphicsDynamicLod::RoundOp::None) {
                if (const auto c = const_f32(def->words[3]); c && std::isfinite(*c)) {
                    scale *= *c; cur = def->words[4];
                } else if (const auto c2 = const_f32(def->words[4]); c2 && std::isfinite(*c2)) {
                    scale *= *c2; cur = def->words[3];
                } else {
                    return fail_at(def);
                }
            } else if (dop == SpvOpExtInst && def->extended_set == SPV_EXT_INST_TYPE_GLSL_STD_450 &&
                       def->words.size() >= 6) {
                const auto ext_op = def->words[4];
                if ((ext_op == GLSLstd450FClamp || ext_op == GLSLstd450NClamp) && def->words.size() == 8 &&
                    scale == 1.0f && bias == 0.0f && round_op == MetalGraphicsDynamicLod::RoundOp::None) {
                    const auto lo = const_f32(def->words[6]);
                    const auto hi = const_f32(def->words[7]);
                    if (lo && hi && std::isfinite(*lo) && std::isfinite(*hi) && *lo <= *hi) {
                        clamp_min = std::max(clamp_min, *lo);
                        clamp_max = std::min(clamp_max, *hi);
                        has_clamp = true;
                        cur = def->words[5];
                    } else {
                        return fail_at(def);
                    }
                } else if ((ext_op == GLSLstd450FMin || ext_op == GLSLstd450NMin) && def->words.size() == 7 &&
                           scale == 1.0f && bias == 0.0f && round_op == MetalGraphicsDynamicLod::RoundOp::None) {
                    if (const auto c = const_f32(def->words[5]); c && std::isfinite(*c)) {
                        clamp_max = std::min(clamp_max, *c); has_clamp = true; cur = def->words[6];
                    } else if (const auto c2 = const_f32(def->words[6]); c2 && std::isfinite(*c2)) {
                        clamp_max = std::min(clamp_max, *c2); has_clamp = true; cur = def->words[5];
                    } else {
                        return fail_at(def);
                    }
                } else if ((ext_op == GLSLstd450FMax || ext_op == GLSLstd450NMax) && def->words.size() == 7 &&
                           scale == 1.0f && bias == 0.0f && round_op == MetalGraphicsDynamicLod::RoundOp::None) {
                    if (const auto c = const_f32(def->words[5]); c && std::isfinite(*c)) {
                        clamp_min = std::max(clamp_min, *c); has_clamp = true; cur = def->words[6];
                    } else if (const auto c2 = const_f32(def->words[6]); c2 && std::isfinite(*c2)) {
                        clamp_min = std::max(clamp_min, *c2); has_clamp = true; cur = def->words[5];
                    } else {
                        return fail_at(def);
                    }
                } else if ((ext_op == GLSLstd450Round || ext_op == GLSLstd450RoundEven ||
                            ext_op == GLSLstd450Floor || ext_op == GLSLstd450Ceil ||
                            ext_op == GLSLstd450Trunc || ext_op == GLSLstd450FAbs) &&
                           def->words.size() == 6 && scale == 1.0f && bias == 0.0f &&
                           round_op == MetalGraphicsDynamicLod::RoundOp::None) {
                    switch (ext_op) {
                    case GLSLstd450Round: round_op = MetalGraphicsDynamicLod::RoundOp::Round; break;
                    case GLSLstd450RoundEven: round_op = MetalGraphicsDynamicLod::RoundOp::RoundEven; break;
                    case GLSLstd450Floor: round_op = MetalGraphicsDynamicLod::RoundOp::Floor; break;
                    case GLSLstd450Ceil: round_op = MetalGraphicsDynamicLod::RoundOp::Ceil; break;
                    case GLSLstd450Trunc: round_op = MetalGraphicsDynamicLod::RoundOp::Trunc; break;
                    case GLSLstd450FAbs: round_op = MetalGraphicsDynamicLod::RoundOp::FAbs; break;
                    default: break;
                    }
                    cur = def->words[5];
                } else if (ext_op == GLSLstd450Fma && def->words.size() == 8 && !has_clamp &&
                           round_op == MetalGraphicsDynamicLod::RoundOp::None) {
                    const auto c_add = const_f32(def->words[7]);
                    const auto c_a = const_f32(def->words[5]);
                    const auto c_b = const_f32(def->words[6]);
                    if (c_add && std::isfinite(*c_add)) {
                        if (c_a && std::isfinite(*c_a)) {
                            bias += scale * (*c_add); scale *= *c_a; cur = def->words[6];
                        } else if (c_b && std::isfinite(*c_b)) {
                            bias += scale * (*c_add); scale *= *c_b; cur = def->words[5];
                        } else {
                            return fail_at(def);
                        }
                    } else {
                        return fail_at(def);
                    }
                } else {
                    return fail_at(def);
                }
            } else if (dop == SpvOpLoad && def->words.size() >= 4) {
                const Id ptr = def->words[3];
                const auto* ac = ptr < bound ? module.definitions[ptr] : nullptr;
                if (input_lod_out && ac && ac->Op() == SpvOpVariable && ac->words.size() >= 4 &&
                    ac->words[3] == SpvStorageClassInput && descriptors[ptr].location) {
                    const std::uint32_t comp = vec_comp.value_or(0u);
                    if (comp < 4) {
                        *input_lod_out = MetalGraphicsInputLod{
                            *descriptors[ptr].location, comp, scale, bias, clamp_min, clamp_max, round_op,
                            *descriptors[samp_var].set, *descriptors[samp_var].binding,
                        };
                    }
                    return std::nullopt;
                }
                if (!ac || (ac->Op() != SpvOpAccessChain && ac->Op() != SpvOpInBoundsAccessChain) ||
                    ac->words.size() < 5) {
                    return fail_at(ac ? ac : def);
                }
                const Id bvar = ac->words[3];
                if (ac->words.size() == 5) {
                    const auto* vdef = (bvar < bound) ? module.definitions[bvar] : nullptr;
                    if (input_lod_out && vdef && vdef->Op() == SpvOpVariable && vdef->words.size() >= 4 &&
                        vdef->words[3] == SpvStorageClassInput && descriptors[bvar].location) {
                        if (const auto c = const_u32(ac->words[4]); c && *c < 4) {
                            *input_lod_out = MetalGraphicsInputLod{
                                *descriptors[bvar].location, *c, scale, bias, clamp_min, clamp_max, round_op,
                                *descriptors[samp_var].set, *descriptors[samp_var].binding,
                            };
                            return std::nullopt;
                        }
                    }
                    const std::uint32_t sc = (vdef && vdef->Op() == SpvOpVariable && vdef->words.size() >= 4)
                        ? vdef->words[3] : 0xffu;
                    if (fail_op_out) *fail_op_out = (sc << 16) | ac->Op();
                    return std::nullopt;
                }
                if (bvar >= bound || !buf_vars[bvar].valid) return fail_at(def);
                const auto member = const_u32(ac->words[4]);
                const auto idx = const_u32(ac->words[5]);
                if (!member || *member != 0 || !idx) return fail_at(def);
                std::uint32_t comp = 0;
                if (ac->words.size() == 7) {
                    if (!buf_vars[bvar].is_vec) return fail_at(def);
                    const auto c = const_u32(ac->words[6]);
                    if (!c || *c >= 4) return fail_at(def);
                    comp = *c;
                } else if (ac->words.size() == 6) {
                    if (buf_vars[bvar].is_vec) {
                        if (!vec_comp || *vec_comp >= 4) return fail_at(def);
                        comp = *vec_comp;
                    }
                } else {
                    return fail_at(def);
                }
                const std::uint64_t byte_off = std::uint64_t{*idx} * buf_vars[bvar].elem_stride + comp * 4u;
                if (byte_off > UINT32_MAX - 4u) return fail_at(def);
                return MetalGraphicsDynamicLod{
                    buf_vars[bvar].set, buf_vars[bvar].binding,
                    static_cast<std::uint32_t>(byte_off),
                    cast_kind.value_or(buf_vars[bvar].elem_kind),
                    scale, bias, clamp_min, clamp_max, round_op,
                    *descriptors[samp_var].set, *descriptors[samp_var].binding,
                };
            } else {
                return fail_at(def);
            }
        }
        return std::nullopt;
    };

    const auto add_sampler = [&](MetalGraphicsImageSampleUsage& u, Id samp_var) {
        const std::pair<std::uint32_t, std::uint32_t> sb{*descriptors[samp_var].set, *descriptors[samp_var].binding};
        if (std::ranges::find(u.samplers, sb) == u.samplers.end()) u.samplers.push_back(sb);
    };

    for (const auto& ins : module.instructions) {
        const auto op = ins.Op();
        const auto w = ins.words;
        if (op == SpvOpDecorate || op == SpvOpMemberDecorate || op == SpvOpName || op == SpvOpMemberName ||
            op == SpvOpEntryPoint || op == SpvOpVariable || op == SpvOpLoad || op == SpvOpCopyObject ||
            op == SpvOpSampledImage || op == SpvOpImage) {
            continue;
        }
        for (const auto raw_i : ins.id_operands) {
            const std::size_t i = raw_i;
            if (i >= w.size()) continue;
            const Id ref = w[i];
            if (ref >= bound) continue;
            Id img_var = 0;
            Id samp_var = 0;
            if (img_var_to_idx[ref] != std::size_t(-1)) {
                img_var = ref;
            } else if (img_val_owner[ref]) {
                img_var = img_val_owner[ref];
            } else if (sampled_img_owner[ref].first) {
                img_var = sampled_img_owner[ref].first;
                samp_var = sampled_img_owner[ref].second;
            } else {
                continue;
            }
            auto& u = result[img_var_to_idx[img_var]];
            if (i != 3) {
                u.unknown_lod = true;
                u.unknown_op = op;
                u.unknown_op_idx = static_cast<std::uint32_t>(i);
                continue;
            }
            if (op == SpvOpImageFetch) {
                if (w.size() == 5 || (w.size() == 6 && w[5] == SpvImageOperandsMaskNone)) {
                    u.fixed_mip_mask |= 1u;
                } else if (w.size() >= 7 && (w[5] & SpvImageOperandsLodMask) &&
                           (w[5] & ~(SpvImageOperandsLodMask | SpvImageOperandsConstOffsetMask |
                                     SpvImageOperandsOffsetMask)) == 0) {
                    // Lod is always the first extra operand when LodMask is set (bit 1 < Offset bits 3/4).
                    if (const auto lod = const_u32(w[6]); lod && *lod < 32) {
                        u.fixed_mip_mask |= (1u << *lod);
                    } else {
                        u.unknown_lod = true;
                        u.unknown_op = op;
                        u.unknown_op_idx = 6;
                    }
                } else {
                    u.unknown_lod = true;
                    u.unknown_op = op;
                    u.unknown_op_idx = 5;
                }
            } else if ((op == SpvOpImageSampleExplicitLod || op == SpvOpImageSampleDrefExplicitLod ||
                        op == SpvOpImageSampleProjExplicitLod || op == SpvOpImageSampleProjDrefExplicitLod) &&
                       samp_var) {
                const std::size_t mask_idx = (op == SpvOpImageSampleDrefExplicitLod ||
                                              op == SpvOpImageSampleProjDrefExplicitLod) ? 6u : 5u;
                bool handled_const_lod = false;
                if (w.size() > mask_idx + 1 && (w[mask_idx] & SpvImageOperandsLodMask) &&
                    (w[mask_idx] & SpvImageOperandsBiasMask) == 0) {
                    if (const auto lod = const_f32(w[mask_idx + 1]);
                        lod && std::isfinite(*lod) && *lod >= 0.0f && *lod < 31.0f) {
                        u.explicit_samples.emplace_back(*descriptors[samp_var].set, *descriptors[samp_var].binding, *lod);
                        handled_const_lod = true;
                    } else {
                        std::uint32_t fail_op = 0;
                        std::optional<MetalGraphicsInputLod> in_lod;
                        if (const auto dyn = resolve_dynamic_lod(w[mask_idx + 1], samp_var, &fail_op, &in_lod)) {
                            u.dynamic_lods.push_back(*dyn);
                            handled_const_lod = true;
                        } else if (in_lod) {
                            u.input_lods.push_back(*in_lod);
                            handled_const_lod = true;
                        } else {
                            u.fallback_sample_op = op;
                            u.fallback_lod_op = fail_op;
                        }
                    }
                }
                if (!handled_const_lod) {
                    add_sampler(u, samp_var);
                }
            } else if ((op == SpvOpImageSampleImplicitLod || op == SpvOpImageSampleDrefImplicitLod ||
                        op == SpvOpImageSampleProjImplicitLod || op == SpvOpImageSampleProjDrefImplicitLod) &&
                       samp_var) {
                u.fallback_sample_op = op;
                add_sampler(u, samp_var);
            } else if ((op == SpvOpImageGather || op == SpvOpImageDrefGather) && samp_var) {
                u.fixed_mip_mask |= 1u;
            } else if (op == SpvOpImageQuerySize) {
                u.fixed_mip_mask |= 1u;
            } else if (op == SpvOpImageQuerySizeLod && w.size() >= 5) {
                if (const auto lod = const_u32(w[4]); lod && *lod < 32) {
                    if (*lod > 0) u.queries_mips = true;
                } else {
                    u.queries_mips = true;
                }
            } else if (op == SpvOpImageQueryLevels || op == SpvOpImageQueryLod) {
                u.queries_mips = true;
            } else {
                u.unknown_lod = true;
                u.unknown_op = op;
                u.unknown_op_idx = static_cast<std::uint32_t>(samp_var ? 99 : 98);
            }
        }
    }

    // Prove dominating read-only buffer branch guards for sampled images in single-function modules.
    std::size_t entry_count = 0;
    std::size_t func_count = 0;
    for (const auto& ins : module.instructions) {
        const auto op = ins.Op();
        if (op == SpvOpEntryPoint) ++entry_count;
        else if (op == SpvOpFunction) ++func_count;
        else if (op == SpvOpStore || (op >= SpvOpAtomicLoad && op <= SpvOpAtomicUMax)) {
            const std::size_t ptr_idx = (op == SpvOpStore) ? 1u : 3u;
            if (ins.words.size() > ptr_idx) {
                Id p = ins.words[ptr_idx];
                for (int d = 0; d < 8 && p < bound; ++d) {
                    if (buf_vars[p].valid) { buf_vars[p].readonly = false; break; }
                    const auto* def = module.definitions[p];
                    if (!def) break;
                    if ((def->Op() == SpvOpAccessChain || def->Op() == SpvOpInBoundsAccessChain ||
                         def->Op() == SpvOpCopyObject) && def->words.size() >= 4) {
                        p = def->words[3];
                    } else {
                        break;
                    }
                }
            }
        }
    }
    if (entry_count == 1 && func_count == 1) {
        struct GuardBlock {
            Id label = 0;
            std::uint16_t term_op = 0;
            Id cond = 0;
            int target0 = -1;
            int target1 = -1;
            std::vector<int> switch_targets{};
            std::vector<int> preds{};
        };
        std::vector<GuardBlock> blocks;
        std::vector<int> label_to_block(bound, -1);
        std::vector<int> inst_block(module.instructions.size(), -1);
        int cur_b = -1;
        for (std::size_t i = 0; i < module.instructions.size(); ++i) {
            const auto& ins = module.instructions[i];
            if (ins.Op() == SpvOpLabel && ins.result < bound) {
                cur_b = static_cast<int>(blocks.size());
                blocks.push_back(GuardBlock{.label = ins.result});
                label_to_block[ins.result] = cur_b;
            }
            inst_block[i] = cur_b;
            if (ins.Op() == SpvOpFunctionEnd) cur_b = -1;
        }
        for (std::size_t i = 0; i < module.instructions.size(); ++i) {
            const int b = inst_block[i];
            if (b < 0) continue;
            const auto& ins = module.instructions[i];
            const auto op = ins.Op();
            const auto w = ins.words;
            const auto link = [&](Id lbl) -> int {
                if (lbl >= bound || label_to_block[lbl] < 0) return -1;
                const int dst = label_to_block[lbl];
                blocks[dst].preds.push_back(b);
                return dst;
            };
            if (op == SpvOpBranch && w.size() == 2) {
                blocks[b].term_op = op;
                blocks[b].target0 = link(w[1]);
            } else if (op == SpvOpBranchConditional && w.size() >= 4) {
                blocks[b].term_op = op;
                blocks[b].cond = w[1];
                blocks[b].target0 = link(w[2]);
                blocks[b].target1 = link(w[3]);
            } else if (op == SpvOpSwitch && w.size() >= 3) {
                blocks[b].term_op = op;
                blocks[b].switch_targets.push_back(link(w[2]));
                for (std::size_t k = 4; k < w.size(); k += 2) {
                    blocks[b].switch_targets.push_back(link(w[k]));
                }
            }
        }
        std::vector<std::vector<int>> use_blocks(result.size());
        for (std::size_t i = 0; i < module.instructions.size(); ++i) {
            const int b = inst_block[i];
            if (b < 0) continue;
            const auto& ins = module.instructions[i];
            if (IsMetadataOrInterfaceOp(ins.Op())) continue;
            for (const auto op_idx : ins.id_operands) {
                const Id ref = ins.words[op_idx];
                if (ref >= bound) continue;
                Id img_var = 0;
                if (img_var_to_idx[ref] != std::size_t(-1)) img_var = ref;
                else if (img_val_owner[ref]) img_var = img_val_owner[ref];
                else if (sampled_img_owner[ref].first) img_var = sampled_img_owner[ref].first;
                if (img_var) {
                    auto& ub = use_blocks[img_var_to_idx[img_var]];
                    if (ub.empty() || ub.back() != b) ub.push_back(b);
                }
            }
        }
        const auto match_direct_ro_load = [&](Id id, Id* out_bvar = nullptr,
                                              std::uint32_t* out_elem_idx = nullptr)
            -> std::optional<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>> {
            const auto* ld = module.Definition(id, SpvOpLoad);
            if (!ld || ld->words.size() < 4 || ld->words[3] >= bound) return std::nullopt;
            const auto* ac = module.definitions[ld->words[3]];
            if (!ac || (ac->Op() != SpvOpAccessChain && ac->Op() != SpvOpInBoundsAccessChain) ||
                ac->words.size() < 6) return std::nullopt;
            const Id bvar = ac->words[3];
            if (bvar >= bound || !buf_vars[bvar].valid || !buf_vars[bvar].readonly) return std::nullopt;
            const auto member = const_u32(ac->words[4]);
            const auto idx = const_u32(ac->words[5]);
            if (!member || *member != 0 || !idx) return std::nullopt;
            std::uint32_t comp = 0;
            if (ac->words.size() == 7) {
                if (!buf_vars[bvar].is_vec) return std::nullopt;
                const auto c = const_u32(ac->words[6]);
                if (!c || *c >= 4) return std::nullopt;
                comp = *c;
            } else if (ac->words.size() != 6 || buf_vars[bvar].is_vec) {
                return std::nullopt;
            }
            const std::uint64_t byte_off = std::uint64_t{*idx} * buf_vars[bvar].elem_stride + comp * 4u;
            if (byte_off > UINT32_MAX - 4u) return std::nullopt;
            if (out_bvar) *out_bvar = bvar;
            if (out_elem_idx) *out_elem_idx = *idx;
            return std::tuple{buf_vars[bvar].set, buf_vars[bvar].binding, static_cast<std::uint32_t>(byte_off)};
        };
        const auto is_valid_buffers_check = [&](Id cid) -> bool {
            const auto* ne = module.Definition(cid, SpvOpINotEqual);
            if (!ne || ne->words.size() != 5) return false;
            const auto z = const_u32(ne->words[4]);
            if (!z || *z != 0u) return false;
            const auto* ba = module.Definition(ne->words[3], SpvOpBitwiseAnd);
            if (!ba || ba->words.size() != 5 || !const_u32(ba->words[4])) return false;
            const auto* ld = module.Definition(ba->words[3], SpvOpLoad);
            if (!ld || ld->words.size() < 4) return false;
            const auto* ac = module.Definition(ld->words[3], SpvOpAccessChain);
            if (!ac || ac->words.size() < 5) return false;
            const auto* pv = module.Definition(ac->words[3], SpvOpVariable);
            return pv && pv->words.size() >= 4 && pv->words[3] == SpvStorageClassPushConstant;
        };
        const auto is_bounds_check_cond = [&](Id cid, Id bvar, std::uint32_t elem_idx) -> bool {
            const auto check_lt = [&](Id cmp_id) -> bool {
                const auto* lt = module.Definition(cmp_id, SpvOpULessThan);
                if (!lt || lt->words.size() != 5) return false;
                const auto c = const_u32(lt->words[3]);
                if (!c || *c != elem_idx) return false;
                const auto* al = module.Definition(lt->words[4], SpvOpArrayLength);
                return al && al->words.size() == 5 && al->words[3] == bvar && al->words[4] == 0u;
            };
            if (check_lt(cid)) return true;
            if (const auto* land = module.Definition(cid, SpvOpLogicalAnd); land && land->words.size() == 5) {
                return (check_lt(land->words[3]) && is_valid_buffers_check(land->words[4])) ||
                       (check_lt(land->words[4]) && is_valid_buffers_check(land->words[3]));
            }
            return false;
        };
        const auto match_ro_buf_word = [&](Id id)
            -> std::optional<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>> {
            Id cur = id;
            for (int d = 0; d < 6 && cur < bound; ++d) {
                const auto* def = module.definitions[cur];
                if (!def) return std::nullopt;
                if ((def->Op() == SpvOpCopyObject || def->Op() == SpvOpBitcast) && def->words.size() >= 4) {
                    cur = def->words[3];
                    continue;
                }
                if (def->Op() == SpvOpLoad) return match_direct_ro_load(cur);
                if (def->Op() == SpvOpPhi && def->words.size() == 7) {
                    const Id v0 = def->words[3], l0 = def->words[4];
                    const Id v1 = def->words[5], l1 = def->words[6];
                    const auto is_zero = [&](Id x) {
                        const auto u = const_u32(x);
                        if (u && *u == 0u) return true;
                        const auto f = const_f32(x);
                        return f && *f == 0.0f;
                    };
                    Id load_val = 0, load_lbl = 0, zero_lbl = 0;
                    if (is_zero(v1)) { load_val = v0; load_lbl = l0; zero_lbl = l1; }
                    else if (is_zero(v0)) { load_val = v1; load_lbl = l1; zero_lbl = l0; }
                    else return std::nullopt;
                    Id bvar = 0;
                    std::uint32_t elem_idx = 0;
                    const auto loaded = match_direct_ro_load(load_val, &bvar, &elem_idx);
                    if (!loaded || load_lbl >= bound || zero_lbl >= bound) return std::nullopt;
                    const int lb = label_to_block[load_lbl];
                    const int zb = label_to_block[zero_lbl];
                    if (lb < 0 || zb < 0 || blocks[lb].preds.size() != 1 || blocks[zb].preds.size() != 1 ||
                        blocks[lb].preds[0] != blocks[zb].preds[0]) return std::nullopt;
                    const auto& pred = blocks[blocks[lb].preds[0]];
                    if (pred.term_op != SpvOpBranchConditional || pred.target0 != lb || pred.target1 != zb) {
                        return std::nullopt;
                    }
                    if (!is_bounds_check_cond(pred.cond, bvar, elem_idx)) return std::nullopt;
                    return loaded;
                }
                return std::nullopt;
            }
            return std::nullopt;
        };
        const auto parse_guard_atoms = [&](auto&& self, Id cid, bool want_true,
                                           std::vector<MetalGraphicsBufferGuard>& out, int depth) -> void {
            if (depth > 6 || cid >= bound) return;
            const auto* def = module.definitions[cid];
            if (!def) return;
            const auto op = def->Op();
            const auto w = def->words;
            if (op == SpvOpLogicalNot && w.size() == 4) {
                self(self, w[3], !want_true, out, depth + 1);
                return;
            }
            if (op == SpvOpLogicalAnd && w.size() == 5 && want_true) {
                self(self, w[3], true, out, depth + 1);
                self(self, w[4], true, out, depth + 1);
                return;
            }
            if (op == SpvOpLogicalOr && w.size() == 5 && !want_true) {
                self(self, w[3], false, out, depth + 1);
                self(self, w[4], false, out, depth + 1);
                return;
            }
            if ((op == SpvOpFOrdGreaterThan || op == SpvOpFOrdLessThan) && w.size() == 5) {
                const Id lhs = (op == SpvOpFOrdGreaterThan) ? w[3] : w[4];
                const Id rhs = (op == SpvOpFOrdGreaterThan) ? w[4] : w[3];
                const auto z = const_f32(rhs);
                if (z && *z == 0.0f) {
                    if (const auto bw = match_ro_buf_word(lhs)) {
                        out.push_back(MetalGraphicsBufferGuard{
                            std::get<0>(*bw), std::get<1>(*bw), std::get<2>(*bw),
                            want_true ? MetalGraphicsBufferGuard::Compare::FloatGreaterThanZero
                                      : MetalGraphicsBufferGuard::Compare::FloatNotGreaterThanZero,
                        });
                    }
                }
            } else if ((op == SpvOpINotEqual || op == SpvOpIEqual) && w.size() == 5) {
                const bool ne = (op == SpvOpINotEqual) == want_true;
                Id val = 0;
                if (const auto z = const_u32(w[4]); z && *z == 0u) val = w[3];
                else if (const auto z2 = const_u32(w[3]); z2 && *z2 == 0u) val = w[4];
                if (val) {
                    if (const auto bw = match_ro_buf_word(val)) {
                        out.push_back(MetalGraphicsBufferGuard{
                            std::get<0>(*bw), std::get<1>(*bw), std::get<2>(*bw),
                            ne ? MetalGraphicsBufferGuard::Compare::UintNonZero
                               : MetalGraphicsBufferGuard::Compare::UintZero,
                        });
                    }
                }
            }
        };
        if (!blocks.empty()) {
            std::vector<bool> visited(blocks.size(), false);
            std::vector<int> stack;
            const auto record_edge_guards = [&](int skip_from, int skip_to,
                                                const std::vector<MetalGraphicsBufferGuard>& atoms) {
                if (atoms.empty() || skip_to < 0) return;
                std::fill(visited.begin(), visited.end(), false);
                stack.clear();
                visited[0] = true;
                stack.push_back(0);
                while (!stack.empty()) {
                    const int u = stack.back();
                    stack.pop_back();
                    const auto push_edge = [&](int v) {
                        if (v < 0 || (u == skip_from && v == skip_to) || visited[v]) return;
                        visited[v] = true;
                        stack.push_back(v);
                    };
                    if (blocks[u].term_op == SpvOpBranch) {
                        push_edge(blocks[u].target0);
                    } else if (blocks[u].term_op == SpvOpBranchConditional) {
                        push_edge(blocks[u].target0);
                        push_edge(blocks[u].target1);
                    } else if (blocks[u].term_op == SpvOpSwitch) {
                        for (const int v : blocks[u].switch_targets) push_edge(v);
                    }
                }
                for (std::size_t idx = 0; idx < result.size(); ++idx) {
                    if (use_blocks[idx].empty()) continue;
                    const bool any_reached = std::ranges::any_of(use_blocks[idx], [&](int b) {
                        return visited[b];
                    });
                    if (!any_reached) {
                        for (const auto& g : atoms) {
                            if (std::ranges::find(result[idx].guards, g) == result[idx].guards.end()) {
                                result[idx].guards.push_back(g);
                            }
                        }
                    }
                }
            };
            std::vector<MetalGraphicsBufferGuard> atoms;
            for (int b = 0; b < static_cast<int>(blocks.size()); ++b) {
                if (blocks[b].term_op != SpvOpBranchConditional || blocks[b].target0 == blocks[b].target1) continue;
                atoms.clear();
                parse_guard_atoms(parse_guard_atoms, blocks[b].cond, true, atoms, 0);
                record_edge_guards(b, blocks[b].target0, atoms);
                atoms.clear();
                parse_guard_atoms(parse_guard_atoms, blocks[b].cond, false, atoms, 0);
                record_edge_guards(b, blocks[b].target1, atoms);
            }
        }
    }

    return result;
}

const std::vector<MetalGraphicsImageSampleUsage>* GraphicsImageSampleUsage(
    const MetalVerifiedShaderStage& stage) {
    if (!stage.cached_image_sample_usage && stage.program.orb_hash && !stage.program.spirv.empty()) {
        struct UsageKey {
            std::uint64_t orb_hash = 0;
            std::uint64_t spirv_hash = 0;
            std::size_t spirv_words = 0;
            bool operator==(const UsageKey&) const = default;
        };
        struct UsageKeyHash {
            std::size_t operator()(const UsageKey& k) const noexcept {
                std::uint64_t h = k.orb_hash ^ (k.spirv_hash * 0x9e3779b97f4a7c15ull) ^
                                  (static_cast<std::uint64_t>(k.spirv_words) * 0xbf58476d1ce4e5b9ull);
                return static_cast<std::size_t>(h ^ (h >> 29));
            }
        };
        const std::string_view spv_bytes{
            reinterpret_cast<const char*>(stage.program.spirv.data()),
            stage.program.spirv.size() * sizeof(std::uint32_t)};
        const UsageKey key{*stage.program.orb_hash,
                           static_cast<std::uint64_t>(std::hash<std::string_view>{}(spv_bytes)),
                           stage.program.spirv.size()};
        static std::mutex s_usage_mu;
        static std::unordered_map<UsageKey, std::shared_ptr<const std::vector<MetalGraphicsImageSampleUsage>>,
                                  UsageKeyHash> s_usage_cache;
        {
            std::scoped_lock lk{s_usage_mu};
            if (const auto it = s_usage_cache.find(key); it != s_usage_cache.end()) {
                stage.cached_image_sample_usage = it->second;
                return stage.cached_image_sample_usage.get();
            }
        }
        auto analyzed = std::make_shared<const std::vector<MetalGraphicsImageSampleUsage>>(
            AnalyzeGraphicsImageSampleUsage(stage.program.spirv));
        {
            std::scoped_lock lk{s_usage_mu};
            if (s_usage_cache.size() >= 8192) s_usage_cache.clear();
            auto [it, _] = s_usage_cache.try_emplace(key, std::move(analyzed));
            stage.cached_image_sample_usage = it->second;
        }
    }
    return stage.cached_image_sample_usage.get();
}


std::optional<MetalVertexOutputLod> ResolveVertexOutputLod(
    std::span<const std::uint32_t> vs_spirv, std::uint32_t location, std::uint32_t component) {
    using namespace spirv;
    constexpr std::uint32_t kMaxBound = 1u << 20;
    if (component >= 4 || vs_spirv.size() < 5 || vs_spirv[0] != SpvMagicNumber ||
        vs_spirv[3] == 0 || vs_spirv[3] > kMaxBound) {
        return std::nullopt;
    }
    Module module{vs_spirv, {}, std::vector<const Instruction*>(vs_spirv[3])};
    if (!module.Parse()) return std::nullopt;
    const std::size_t bound = module.definitions.size();

    struct Desc {
        std::optional<std::uint32_t> set;
        std::optional<std::uint32_t> binding;
        std::optional<std::uint32_t> location;
    };
    std::vector<Desc> descs(bound);
    for (const auto& ins : module.instructions) {
        if (ins.Op() != SpvOpDecorate || ins.words.size() != 4 || ins.words[1] >= bound) continue;
        if (ins.words[2] == SpvDecorationDescriptorSet) descs[ins.words[1]].set = ins.words[3];
        else if (ins.words[2] == SpvDecorationBinding) descs[ins.words[1]].binding = ins.words[3];
        else if (ins.words[2] == SpvDecorationLocation) descs[ins.words[1]].location = ins.words[3];
    }

    auto const_u32_impl = [&](auto& self, Id id, int depth) -> std::optional<std::uint32_t> {
        if (depth > 8 || id >= bound || !module.definitions[id]) return std::nullopt;
        const auto& ins = *module.definitions[id];
        const auto op = ins.Op();
        if (op == SpvOpConstant && ins.words.size() == 4) return ins.words[3];
        if (op == SpvOpConstantNull && ins.words.size() == 3) return 0u;
        if ((op == SpvOpCopyObject || op == SpvOpBitcast) && ins.words.size() >= 4) {
            return self(self, ins.words[3], depth + 1);
        }
        if (ins.words.size() == 5 &&
            (op == SpvOpIAdd || op == SpvOpISub || op == SpvOpIMul ||
             op == SpvOpShiftLeftLogical || op == SpvOpShiftRightLogical ||
             op == SpvOpBitwiseOr || op == SpvOpBitwiseAnd)) {
            const auto a = self(self, ins.words[3], depth + 1);
            const auto b = self(self, ins.words[4], depth + 1);
            if (!a || !b) return std::nullopt;
            switch (op) {
            case SpvOpIAdd: return *a + *b;
            case SpvOpISub: return *a - *b;
            case SpvOpIMul: return *a * *b;
            case SpvOpShiftLeftLogical: return *b < 32 ? (*a << *b) : 0u;
            case SpvOpShiftRightLogical: return *b < 32 ? (*a >> *b) : 0u;
            case SpvOpBitwiseOr: return *a | *b;
            case SpvOpBitwiseAnd: return *a & *b;
            default: return std::nullopt;
            }
        }
        return std::nullopt;
    };
    auto const_u32 = [&](Id id) -> std::optional<std::uint32_t> {
        return const_u32_impl(const_u32_impl, id, 0);
    };
    auto const_f32 = [&](Id id) -> std::optional<float> {
        if (id >= bound || !module.definitions[id]) return std::nullopt;
        const auto& ins = *module.definitions[id];
        if (ins.Op() == SpvOpConstantNull && ins.words.size() == 3) {
            const auto* ty = ins.type < bound ? module.definitions[ins.type] : nullptr;
            if (ty && ty->Op() == SpvOpTypeFloat && ty->words.size() == 3 && ty->words[2] == 32) return 0.0f;
            return std::nullopt;
        }
        if (ins.Op() != SpvOpConstant || ins.words.size() != 4) return std::nullopt;
        const auto* ty = ins.type < bound ? module.definitions[ins.type] : nullptr;
        if (!ty || ty->Op() != SpvOpTypeFloat || ty->words.size() != 3 || ty->words[2] != 32) return std::nullopt;
        float v = 0.0f;
        std::memcpy(&v, &ins.words[3], sizeof(v));
        return v;
    };

    Id out_var = 0;
    for (const auto& ins : module.instructions) {
        if (ins.Op() != SpvOpVariable || ins.words.size() < 4) continue;
        if (ins.words[3] == SpvStorageClassOutput && ins.result < bound &&
            descs[ins.result].location == location) {
            out_var = ins.result;
            break;
        }
    }
    if (!out_var) return std::nullopt;

    static const bool s_trace_vs_lod = LivePerfEnabled();
    auto log_vs_fail = [&](const char* why, std::uint32_t detail = 0) -> std::optional<MetalVertexOutputLod> {
        if (s_trace_vs_lod) {
            static std::uint32_t s_total = 0;
            static std::array<std::uint64_t, 16> s_seen{};
            static std::uint32_t s_seen_n = 0;
            const std::uint64_t key = (std::uint64_t{location} << 48) | (std::uint64_t{component} << 32) | detail;
            bool dup = false;
            for (std::uint32_t i = 0; i < s_seen_n; ++i) {
                if (s_seen[i] == key) { dup = true; break; }
            }
            if (!dup && s_total < 24) {
                ++s_total;
                if (s_seen_n < s_seen.size()) s_seen[s_seen_n++] = key;
                std::fprintf(stderr, "[live-vslod] loc=%u.%u fail=%s detail=%u\n", location, component, why, detail);
            }
        }
        return std::nullopt;
    };

    Id stored_val = 0;
    bool found_store = false;
    std::optional<std::uint32_t> initial_vec_comp;
    for (const auto& ins : module.instructions) {
        if (ins.Op() != SpvOpStore || ins.words.size() < 3) continue;
        const Id ptr = ins.words[1];
        const Id val = ins.words[2];
        if (ptr == out_var) {
            Id comp_val = 0;
            std::optional<std::uint32_t> comp_idx;
            const auto* vdef = val < bound ? module.definitions[val] : nullptr;
            if (vdef && vdef->Op() == SpvOpCompositeConstruct && vdef->words.size() > 3 + component) {
                comp_val = vdef->words[3 + component];
            } else if (vdef && vdef->Op() == SpvOpVectorShuffle) {
                comp_val = val;
                comp_idx = component;
            } else if (vdef && vdef->Op() == SpvOpCompositeInsert) {
                comp_val = val;
                comp_idx = component;
            } else if (component == 0) {
                comp_val = val;
            } else {
                comp_val = val;
                comp_idx = component;
            }
            if (found_store && (stored_val != comp_val || initial_vec_comp != comp_idx)) {
                return log_vs_fail("multi_store");
            }
            stored_val = comp_val;
            initial_vec_comp = comp_idx;
            found_store = true;
        } else if (ptr < bound && module.definitions[ptr]) {
            const auto* ac = module.definitions[ptr];
            if ((ac->Op() == SpvOpAccessChain || ac->Op() == SpvOpInBoundsAccessChain) &&
                ac->words.size() == 5 && ac->words[3] == out_var) {
                const auto c = const_u32(ac->words[4]);
                if (c && *c == component) {
                    if (found_store && (stored_val != val || initial_vec_comp.has_value())) {
                        return log_vs_fail("multi_store_ac");
                    }
                    stored_val = val;
                    initial_vec_comp.reset();
                    found_store = true;
                }
            }
        }
    }
    if (!found_store || !stored_val) return log_vs_fail("no_store");
    if (!initial_vec_comp) {
        if (const auto cf = const_f32(stored_val); cf && std::isfinite(*cf)) {
            return MetalVertexOutputLod{true, false, *cf, {}};
        }
    }

    struct BufVarInfo {
        bool valid = false;
        std::uint32_t set = 0;
        std::uint32_t binding = 0;
        std::uint32_t elem_stride = 0;
        bool is_vec = false;
        MetalGraphicsDynamicLod::Kind elem_kind = MetalGraphicsDynamicLod::Kind::Float32;
    };
    std::vector<BufVarInfo> buf_vars(bound);
    for (const auto& ins : module.instructions) {
        if (ins.Op() != SpvOpVariable || ins.words.size() < 4) continue;
        const auto sc = ins.words[3];
        if (sc != SpvStorageClassUniform && sc != SpvStorageClassStorageBuffer) continue;
        const Id var = ins.result;
        if (var >= bound || !descs[var].set || !descs[var].binding) continue;
        const auto* ptr_ty = module.Definition(ins.type, SpvOpTypePointer);
        if (!ptr_ty || ptr_ty->words.size() < 4) continue;
        const auto* st_ty = module.Definition(ptr_ty->words[3], SpvOpTypeStruct);
        if (!st_ty || st_ty->words.size() < 3 || st_ty->words[2] >= bound) continue;
        const auto* arr_ty = module.definitions[st_ty->words[2]];
        if (!arr_ty || (arr_ty->Op() != SpvOpTypeRuntimeArray && arr_ty->Op() != SpvOpTypeArray) ||
            arr_ty->words.size() < 3 || arr_ty->words[2] >= bound) continue;
        const auto* elem_ty = module.definitions[arr_ty->words[2]];
        if (!elem_ty) continue;
        BufVarInfo info{};
        info.set = *descs[var].set;
        info.binding = *descs[var].binding;
        if (elem_ty->Op() == SpvOpTypeFloat && elem_ty->words.size() == 3 && elem_ty->words[2] == 32) {
            info.valid = true; info.elem_stride = 4; info.elem_kind = MetalGraphicsDynamicLod::Kind::Float32;
        } else if (elem_ty->Op() == SpvOpTypeInt && elem_ty->words.size() == 4 && elem_ty->words[2] == 32) {
            info.valid = true; info.elem_stride = 4;
            info.elem_kind = elem_ty->words[3] ? MetalGraphicsDynamicLod::Kind::Sint32
                                               : MetalGraphicsDynamicLod::Kind::Uint32;
        } else if (elem_ty->Op() == SpvOpTypeVector && elem_ty->words.size() == 4 && elem_ty->words[3] == 4 &&
                   elem_ty->words[2] < bound) {
            const auto* comp_ty = module.definitions[elem_ty->words[2]];
            if (comp_ty && comp_ty->Op() == SpvOpTypeFloat && comp_ty->words.size() == 3 && comp_ty->words[2] == 32) {
                info.valid = true; info.elem_stride = 16; info.is_vec = true;
                info.elem_kind = MetalGraphicsDynamicLod::Kind::Float32;
            } else if (comp_ty && comp_ty->Op() == SpvOpTypeInt && comp_ty->words.size() == 4 && comp_ty->words[2] == 32) {
                info.valid = true; info.elem_stride = 16; info.is_vec = true;
                info.elem_kind = comp_ty->words[3] ? MetalGraphicsDynamicLod::Kind::Sint32
                                                   : MetalGraphicsDynamicLod::Kind::Uint32;
            }
        }
        if (info.valid) buf_vars[var] = info;
    }

    std::vector<std::uint8_t> builtin_kind(bound, 0); // 1=VertexIndex, 2=InstanceIndex
    for (const auto& ins : module.instructions) {
        if (ins.Op() == SpvOpDecorate && ins.words.size() == 4 && ins.words[2] == SpvDecorationBuiltIn &&
            ins.words[1] < bound) {
            const auto bi = ins.words[3];
            if (bi == SpvBuiltInVertexIndex || bi == SpvBuiltInVertexId) builtin_kind[ins.words[1]] = 1;
            else if (bi == SpvBuiltInInstanceIndex || bi == SpvBuiltInInstanceId) builtin_kind[ins.words[1]] = 2;
        }
    }
    struct LinearIndex {
        std::uint64_t const_off = 0;
        std::uint64_t vertex_mul = 0;
        std::uint64_t instance_mul = 0;
    };
    auto eval_linear_u32 = [&](auto&& self, Id id, int depth) -> std::optional<LinearIndex> {
        if (depth > 16 || id >= bound) return std::nullopt;
        if (const auto c = const_u32(id)) return LinearIndex{*c, 0, 0};
        const auto* d = module.definitions[id];
        if (!d) return std::nullopt;
        const auto op = d->Op();
        if ((op == SpvOpCopyObject || op == SpvOpBitcast) && d->words.size() >= 4) {
            return self(self, d->words[3], depth + 1);
        }
        if (op == SpvOpLoad && d->words.size() >= 4 && d->words[3] < bound) {
            const auto bk = builtin_kind[d->words[3]];
            if (bk == 1) return LinearIndex{0, 1, 0};
            if (bk == 2) return LinearIndex{0, 0, 1};
            return std::nullopt;
        }
        if (op == SpvOpIAdd && d->words.size() == 5) {
            const auto a = self(self, d->words[3], depth + 1);
            const auto b = self(self, d->words[4], depth + 1);
            if (!a || !b) return std::nullopt;
            return LinearIndex{a->const_off + b->const_off, a->vertex_mul + b->vertex_mul,
                               a->instance_mul + b->instance_mul};
        }
        if (op == SpvOpISub && d->words.size() == 5) {
            const auto a = self(self, d->words[3], depth + 1);
            const auto b = const_u32(d->words[4]);
            if (!a || !b || a->const_off < *b) return std::nullopt;
            return LinearIndex{a->const_off - *b, a->vertex_mul, a->instance_mul};
        }
        if (op == SpvOpIMul && d->words.size() == 5) {
            const auto a = self(self, d->words[3], depth + 1);
            const auto b = self(self, d->words[4], depth + 1);
            if (!a || !b) return std::nullopt;
            const bool a_const = (a->vertex_mul == 0 && a->instance_mul == 0);
            const bool b_const = (b->vertex_mul == 0 && b->instance_mul == 0);
            if (a_const) return LinearIndex{a->const_off * b->const_off, a->const_off * b->vertex_mul, a->const_off * b->instance_mul};
            if (b_const) return LinearIndex{a->const_off * b->const_off, a->vertex_mul * b->const_off, a->instance_mul * b->const_off};
            return std::nullopt;
        }
        if (op == SpvOpShiftLeftLogical && d->words.size() == 5) {
            const auto a = self(self, d->words[3], depth + 1);
            const auto sh = const_u32(d->words[4]);
            if (!a || !sh || *sh >= 32) return std::nullopt;
            return LinearIndex{a->const_off << *sh, a->vertex_mul << *sh, a->instance_mul << *sh};
        }
        if (op == SpvOpBitwiseOr && d->words.size() == 5) {
            const auto a = self(self, d->words[3], depth + 1);
            const auto b = self(self, d->words[4], depth + 1);
            if (!a || !b) return std::nullopt;
            if (b->vertex_mul == 0 && b->instance_mul == 0 &&
                ((a->const_off | a->vertex_mul | a->instance_mul) & b->const_off) == 0) {
                return LinearIndex{a->const_off | b->const_off, a->vertex_mul, a->instance_mul};
            }
            if (a->vertex_mul == 0 && a->instance_mul == 0 &&
                ((b->const_off | b->vertex_mul | b->instance_mul) & a->const_off) == 0) {
                return LinearIndex{b->const_off | a->const_off, b->vertex_mul, b->instance_mul};
            }
            return std::nullopt;
        }
        return std::nullopt;
    };

    float scale = 1.0f, bias = 0.0f;
    bool also_zero = false;
    std::optional<MetalGraphicsDynamicLod::Kind> cast_kind;
    std::optional<std::uint32_t> vec_comp = initial_vec_comp;
    std::uint8_t bit_offset = 0;
    std::uint8_t bit_count = 0;
    Id cur = stored_val;
    const auto is_zero_val = [&](Id vid) -> bool {
        for (int s = 0; s < 4 && vid < bound; ++s) {
            if (const auto u = const_u32(vid); u && *u == 0u) return true;
            if (const auto f = const_f32(vid); f && *f == 0.0f) return true;
            const auto* vd = module.definitions[vid];
            if (!vd) return false;
            if (vd->Op() == SpvOpConstantNull) return true;
            if (vd->Op() == SpvOpConstantComposite) {
                for (std::size_t wi = 3; wi < vd->words.size(); ++wi) {
                    const auto u = const_u32(vd->words[wi]);
                    const auto f = const_f32(vd->words[wi]);
                    if (!((u && *u == 0u) || (f && *f == 0.0f))) return false;
                }
                return true;
            }
            if ((vd->Op() == SpvOpCopyObject || vd->Op() == SpvOpBitcast ||
                 vd->Op() == SpvOpConvertUToF || vd->Op() == SpvOpConvertSToF) &&
                vd->words.size() >= 4) {
                vid = vd->words[3];
                continue;
            }
            return false;
        }
        return false;
    };
    const auto vec_len = [&](Id vid) -> std::uint32_t {
        const auto* vd = vid < bound ? module.definitions[vid] : nullptr;
        if (!vd || vd->type >= bound) return 0;
        const auto* ty = module.definitions[vd->type];
        if (ty && ty->Op() == SpvOpTypeVector && ty->words.size() >= 4) return ty->words[3];
        return 0;
    };
    const auto peel_vec_comp = [&](Id vid, std::optional<std::uint32_t> comp)
        -> std::pair<Id, std::optional<std::uint32_t>> {
        for (int s = 0; s < 8 && vid < bound; ++s) {
            const auto* vd = module.definitions[vid];
            if (!vd) break;
            const auto vop = vd->Op();
            if (vop == SpvOpCopyObject && vd->words.size() >= 4) {
                vid = vd->words[3];
            } else if (!comp) {
                break;
            } else if (vop == SpvOpConstantComposite && vd->words.size() > 3 + *comp) {
                vid = vd->words[3 + *comp];
                comp.reset();
            } else if (vop == SpvOpCompositeConstruct && vd->words.size() >= 4) {
                std::uint32_t rem = *comp;
                bool resolved = false;
                for (std::size_t wi = 3; wi < vd->words.size(); ++wi) {
                    const Id op_id = vd->words[wi];
                    const std::uint32_t len = vec_len(op_id);
                    const std::uint32_t w = len ? len : 1u;
                    if (rem < w) {
                        vid = op_id;
                        if (len) comp = rem;
                        else comp.reset();
                        resolved = true;
                        break;
                    }
                    rem -= w;
                }
                if (!resolved) break;
            } else if (vop == SpvOpCompositeInsert && vd->words.size() == 6) {
                if (vd->words[5] == *comp) {
                    vid = vd->words[3];
                    comp.reset();
                } else {
                    vid = vd->words[4];
                }
            } else if (vop == SpvOpVectorShuffle && vd->words.size() > 5 + *comp) {
                const Id sv1 = vd->words[3];
                const Id sv2 = vd->words[4];
                const std::uint32_t idx = vd->words[5 + *comp];
                const std::uint32_t n1 = vec_len(sv1);
                if (!n1 || idx == 0xffffffffu) break;
                if (idx < n1) {
                    vid = sv1;
                    comp = idx;
                } else {
                    vid = sv2;
                    comp = idx - n1;
                }
            } else {
                break;
            }
        }
        return {vid, comp};
    };
    const auto same_vs_lod = [](const MetalVertexOutputLod& a, const MetalVertexOutputLod& b) -> bool {
        if (a.is_const != b.is_const) return false;
        if (a.is_const) return a.const_value == b.const_value;
        return a.dynamic.buf_set == b.dynamic.buf_set &&
               a.dynamic.buf_binding == b.dynamic.buf_binding &&
               a.dynamic.byte_offset == b.dynamic.byte_offset &&
               a.dynamic.kind == b.dynamic.kind &&
               a.dynamic.scale == b.dynamic.scale &&
               a.dynamic.bias == b.dynamic.bias &&
               a.dynamic.bit_offset == b.dynamic.bit_offset &&
               a.dynamic.bit_count == b.dynamic.bit_count &&
               a.dynamic.vertex_stride_bytes == b.dynamic.vertex_stride_bytes &&
               a.dynamic.instance_stride_bytes == b.dynamic.instance_stride_bytes;
    };
    std::vector<Id> active_phis;
    auto resolve_expr = [&](auto& self, Id cur, std::optional<std::uint32_t> vec_comp,
                            float scale, float bias, bool also_zero,
                            std::optional<MetalGraphicsDynamicLod::Kind> cast_kind,
                            std::uint8_t bit_offset, std::uint8_t bit_count,
                            int depth) -> std::optional<MetalVertexOutputLod> {
        for (; depth < 24 && cur < bound; ++depth) {
            if (!vec_comp) {
                if (const auto cf = const_f32(cur); cf && std::isfinite(*cf)) {
                    return MetalVertexOutputLod{true, also_zero, (*cf) * scale + bias, {}};
                }
            }
            const auto* def = module.definitions[cur];
            if (!def) return std::nullopt;
            const auto dop = def->Op();
            if (dop == SpvOpCopyObject && def->words.size() >= 4) {
                cur = def->words[3];
            } else if (dop == SpvOpPhi && def->words.size() >= 7 && (def->words.size() - 3) % 2 == 0) {
                if (std::ranges::find(active_phis, cur) != active_phis.end()) {
                    return std::nullopt;
                }
                active_phis.push_back(cur);
                struct PopGuard {
                    std::vector<Id>& v;
                    ~PopGuard() { v.pop_back(); }
                } pop_guard{active_phis};
                std::optional<MetalVertexOutputLod> unified;
                bool saw_zero = false;
                bool saw_self = false;
                Id first_nz = 0;
                for (std::size_t wi = 3; wi + 1 < def->words.size(); wi += 2) {
                    auto [vi, ci] = peel_vec_comp(def->words[wi], vec_comp);
                    const auto* di = vi < bound ? module.definitions[vi] : nullptr;
                    if (di && di->Op() == SpvOpUndef) continue;
                    if (vi == cur && ci == vec_comp) {
                        saw_self = true;
                        continue;
                    }
                    if (std::ranges::find(active_phis, vi) != active_phis.end()) {
                        saw_self = true;
                        continue;
                    }
                    if (!ci && is_zero_val(vi)) {
                        saw_zero = true;
                        continue;
                    }
                    if (!first_nz) first_nz = vi;
                    auto branch = self(self, vi, ci, scale, bias, also_zero, cast_kind,
                                       bit_offset, bit_count, depth + 1);
                    if (!branch) {
                        const auto* dk = first_nz < bound ? module.definitions[first_nz] : nullptr;
                        const std::uint32_t op0 = dk ? static_cast<std::uint32_t>(dk->Op()) : 0u;
                        const std::uint32_t op1 = di ? static_cast<std::uint32_t>(di->Op()) : 0u;
                        return log_vs_fail("phi_nz", (op0 << 16) | (op1 & 0xffffu));
                    }
                    if (branch->is_const && branch->const_value == 0.0f * scale + bias &&
                        !branch->also_zero && scale == 1.0f && bias == 0.0f) {
                        saw_zero = true;
                        continue;
                    }
                    if (!unified) {
                        unified = *branch;
                    } else if (same_vs_lod(*unified, *branch)) {
                        unified->also_zero |= branch->also_zero;
                    } else {
                        const auto* dk = first_nz < bound ? module.definitions[first_nz] : nullptr;
                        const std::uint32_t op0 = dk ? static_cast<std::uint32_t>(dk->Op()) : 0u;
                        const std::uint32_t op1 = di ? static_cast<std::uint32_t>(di->Op()) : 0u;
                        return log_vs_fail("phi_diff", (op0 << 16) | (op1 & 0xffffu));
                    }
                }
                if (unified) {
                    if (saw_zero) unified->also_zero = true;
                    return unified;
                }
                if (saw_zero) {
                    return MetalVertexOutputLod{true, also_zero, 0.0f * scale + bias, {}};
                }
                if (saw_self) return std::nullopt;
                return log_vs_fail("phi_empty", static_cast<std::uint32_t>(def->words.size()));
            } else if (dop == SpvOpSelect && def->words.size() == 6) {
                auto [v0, c0] = peel_vec_comp(def->words[4], vec_comp);
                auto [v1, c1] = peel_vec_comp(def->words[5], vec_comp);
                if (v0 == v1 && c0 == c1) {
                    cur = v0;
                    vec_comp = c0;
                } else if (!c0 && is_zero_val(v0)) {
                    also_zero = true;
                    cur = v1;
                    vec_comp = c1;
                } else if (!c1 && is_zero_val(v1)) {
                    also_zero = true;
                    cur = v0;
                    vec_comp = c0;
                } else {
                    auto b0 = self(self, v0, c0, scale, bias, also_zero, cast_kind,
                                   bit_offset, bit_count, depth + 1);
                    auto b1 = self(self, v1, c1, scale, bias, also_zero, cast_kind,
                                   bit_offset, bit_count, depth + 1);
                    if (b0 && b1 && same_vs_lod(*b0, *b1)) {
                        b0->also_zero |= b1->also_zero;
                        return b0;
                    }
                    return log_vs_fail("sel_nz", dop);
                }
            } else if (dop == SpvOpConstantComposite && vec_comp && def->words.size() > 3 + *vec_comp) {
                cur = def->words[3 + *vec_comp];
                vec_comp.reset();
            } else if (dop == SpvOpCompositeConstruct && vec_comp && def->words.size() >= 4) {
                // Walk components accounting for vector operands inside OpCompositeConstruct.
                std::uint32_t rem = *vec_comp;
                bool resolved = false;
                for (std::size_t wi = 3; wi < def->words.size(); ++wi) {
                    const Id op_id = def->words[wi];
                    const std::uint32_t len = vec_len(op_id);
                    const std::uint32_t w = len ? len : 1u;
                    if (rem < w) {
                        cur = op_id;
                        if (len) vec_comp = rem;
                        else vec_comp.reset();
                        resolved = true;
                        break;
                    }
                    rem -= w;
                }
                if (!resolved) return log_vs_fail("cc_idx", *vec_comp);
            } else if (dop == SpvOpCompositeInsert && vec_comp && def->words.size() == 6) {
                if (def->words[5] == *vec_comp) {
                    cur = def->words[3];
                    vec_comp.reset();
                } else {
                    cur = def->words[4];
                }
            } else if (dop == SpvOpVectorShuffle && vec_comp && def->words.size() > 5 + *vec_comp) {
                const Id v1 = def->words[3];
                const Id v2 = def->words[4];
                const std::uint32_t idx = def->words[5 + *vec_comp];
                const std::uint32_t n1 = vec_len(v1);
                if (!n1 || idx == 0xffffffffu) return log_vs_fail("shuf", idx);
                if (idx < n1) {
                    cur = v1;
                    vec_comp = idx;
                } else {
                    cur = v2;
                    vec_comp = idx - n1;
                }
            } else if (dop == SpvOpBitcast && def->words.size() >= 4) {
                if (!cast_kind) cast_kind = MetalGraphicsDynamicLod::Kind::Float32;
                cur = def->words[3];
            } else if (dop == SpvOpConvertUToF && def->words.size() >= 4) {
                cast_kind = MetalGraphicsDynamicLod::Kind::Uint32;
                cur = def->words[3];
            } else if (dop == SpvOpConvertSToF && def->words.size() >= 4) {
                cast_kind = MetalGraphicsDynamicLod::Kind::Sint32;
                cur = def->words[3];
            } else if ((dop == SpvOpBitFieldUExtract || dop == SpvOpBitFieldSExtract) && def->words.size() == 6 &&
                       bit_count == 0) {
                const auto off = const_u32(def->words[4]);
                const auto cnt = const_u32(def->words[5]);
                if (!off || !cnt || *cnt == 0 || *off >= 32 || *off + *cnt > 32) {
                    return log_vs_fail("bfe", dop);
                }
                if (!(*off == 0 && *cnt == 32)) {
                    bit_offset = static_cast<std::uint8_t>(*off);
                    bit_count = static_cast<std::uint8_t>(*cnt);
                    if (!cast_kind) {
                        cast_kind = (dop == SpvOpBitFieldSExtract) ? MetalGraphicsDynamicLod::Kind::Sint32
                                                                   : MetalGraphicsDynamicLod::Kind::Uint32;
                    }
                }
                cur = def->words[3];
            } else if (dop == SpvOpShiftRightLogical && def->words.size() == 5 && bit_count == 0) {
                const auto sh = const_u32(def->words[4]);
                if (!sh || *sh >= 32) return log_vs_fail("shr", dop);
                if (*sh > 0) {
                    bit_offset = static_cast<std::uint8_t>(*sh);
                    bit_count = static_cast<std::uint8_t>(32 - *sh);
                    if (!cast_kind) cast_kind = MetalGraphicsDynamicLod::Kind::Uint32;
                }
                cur = def->words[3];
            } else if (dop == SpvOpBitwiseAnd && def->words.size() == 5 && bit_count == 0) {
                const auto m1 = const_u32(def->words[3]);
                const auto m2 = const_u32(def->words[4]);
                const std::optional<std::uint32_t> mask = m1 ? m1 : m2;
                const Id base_id = m1 ? def->words[4] : def->words[3];
                if (!mask || *mask == 0) return log_vs_fail("and", dop);
                const unsigned tz = static_cast<unsigned>(std::countr_zero(*mask));
                const std::uint32_t shifted = *mask >> tz;
                if ((shifted & (shifted + 1u)) != 0) return log_vs_fail("and_mask", *mask);
                const unsigned cnt = static_cast<unsigned>(std::bit_width(shifted));
                if (cnt < 32) {
                    bit_offset = static_cast<std::uint8_t>(tz);
                    bit_count = static_cast<std::uint8_t>(cnt);
                    if (!cast_kind) cast_kind = MetalGraphicsDynamicLod::Kind::Uint32;
                }
                cur = base_id;
            } else if (dop == SpvOpCompositeExtract && def->words.size() == 5 && !vec_comp) {
                vec_comp = def->words[4];
                cur = def->words[3];
            } else if (dop == SpvOpFAdd && def->words.size() == 5) {
                if (const auto c = const_f32(def->words[3]); c && std::isfinite(*c)) {
                    bias += scale * (*c); cur = def->words[4];
                } else if (const auto c2 = const_f32(def->words[4]); c2 && std::isfinite(*c2)) {
                    bias += scale * (*c2); cur = def->words[3];
                } else {
                    return std::nullopt;
                }
            } else if (dop == SpvOpFSub && def->words.size() == 5) {
                if (const auto c2 = const_f32(def->words[4]); c2 && std::isfinite(*c2)) {
                    bias -= scale * (*c2); cur = def->words[3];
                } else {
                    return std::nullopt;
                }
            } else if (dop == SpvOpFMul && def->words.size() == 5) {
                if (const auto c = const_f32(def->words[3]); c && std::isfinite(*c)) {
                    scale *= *c; cur = def->words[4];
                } else if (const auto c2 = const_f32(def->words[4]); c2 && std::isfinite(*c2)) {
                    scale *= *c2; cur = def->words[3];
                } else {
                    return std::nullopt;
                }
            } else if (dop == SpvOpLoad && def->words.size() >= 4) {
                const Id ptr = def->words[3];
                const auto* ac = ptr < bound ? module.definitions[ptr] : nullptr;
                if (!ac || (ac->Op() != SpvOpAccessChain && ac->Op() != SpvOpInBoundsAccessChain) ||
                    ac->words.size() < 6) return log_vs_fail("ac", ac ? ac->Op() : 0u);
                const Id bvar = ac->words[3];
                if (bvar >= bound || !buf_vars[bvar].valid) {
                    static const bool s_log_bvar = LivePerfEnabled();
                    if (s_log_bvar) {
                        static std::uint32_t s_bvar_n = 0;
                        if (s_bvar_n < 8) {
                            ++s_bvar_n;
                            const auto* vd = bvar < bound ? module.definitions[bvar] : nullptr;
                            const std::uint32_t vop = vd ? vd->Op() : 0u;
                            const std::uint32_t vsc = (vd && vd->words.size() >= 4) ? vd->words[3] : 999u;
                            const auto* pty = (vd && vd->type < bound) ? module.definitions[vd->type] : nullptr;
                            const auto* pte = (pty && pty->words.size() >= 4 && pty->words[3] < bound)
                                                  ? module.definitions[pty->words[3]] : nullptr;
                            const auto* m0 = (pte && pte->words.size() >= 4 && pte->words[3] < bound)
                                                 ? module.definitions[pte->words[3]] : nullptr;
                            std::fprintf(stderr,
                                         "[live-vslod-bvar] loc=%u.%u bvar=%u op=%u sc=%u set=%d bind=%d "
                                         "pte_op=%u pte_nw=%zu m0_op=%u m0_nw=%zu ac_nw=%zu\n",
                                         location, component, bvar, vop, vsc,
                                         (bvar < bound && descs[bvar].set) ? int(*descs[bvar].set) : -1,
                                         (bvar < bound && descs[bvar].binding) ? int(*descs[bvar].binding) : -1,
                                         pte ? pte->Op() : 0u, pte ? pte->words.size() : 0u,
                                         m0 ? m0->Op() : 0u, m0 ? m0->words.size() : 0u,
                                         ac->words.size());
                        }
                    }
                    return log_vs_fail("bvar", bvar);
                }
                const auto member = const_u32(ac->words[4]);
                const auto idx_lin = eval_linear_u32(eval_linear_u32, ac->words[5], 0);
                if (!member || *member != 0 || !idx_lin) {
                    const auto* idxd = ac->words[5] < bound ? module.definitions[ac->words[5]] : nullptr;
                    if (s_trace_vs_lod && idxd) {
                        static std::uint32_t s_idx_n = 0;
                        if (s_idx_n < 8) {
                            ++s_idx_n;
                            const auto describe = [&](Id id) {
                                const auto* d = id < bound ? module.definitions[id] : nullptr;
                                const auto c = const_u32(id);
                                std::fprintf(stderr, "(id=%u op=%u c=%d", id, d ? d->Op() : 0u, c ? int(*c) : -1);
                                if (d && d->words.size() >= 4) {
                                    const Id a0 = d->words[3];
                                    const auto* d0 = a0 < bound ? module.definitions[a0] : nullptr;
                                    std::fprintf(stderr, " a0=%u/%u", a0, d0 ? d0->Op() : 0u);
                                }
                                if (d && d->words.size() >= 5) {
                                    const Id a1 = d->words[4];
                                    const auto* d1 = a1 < bound ? module.definitions[a1] : nullptr;
                                    std::fprintf(stderr, " a1=%u/%u", a1, d1 ? d1->Op() : 0u);
                                }
                                std::fprintf(stderr, ")");
                            };
                            std::fprintf(stderr, "[live-vslod-idx] loc=%u.%u bvar=(%u:%u) op=%u",
                                         location, component, buf_vars[bvar].set, buf_vars[bvar].binding, idxd->Op());
                            if (idxd->words.size() >= 4) { std::fprintf(stderr, " L="); describe(idxd->words[3]); }
                            if (idxd->words.size() >= 5) { std::fprintf(stderr, " R="); describe(idxd->words[4]); }
                            std::fprintf(stderr, "\n");
                        }
                    }
                    return log_vs_fail("idx", idxd ? idxd->Op() : 0u);
                }
                std::uint32_t comp = 0;
                if (ac->words.size() == 7) {
                    if (!buf_vars[bvar].is_vec) return log_vs_fail("vec7");
                    const auto c = const_u32(ac->words[6]);
                    if (!c || *c >= 4) return log_vs_fail("comp7");
                    comp = *c;
                } else if (ac->words.size() == 6) {
                    if (buf_vars[bvar].is_vec) {
                        if (!vec_comp || *vec_comp >= 4) return log_vs_fail("comp6");
                        comp = *vec_comp;
                    }
                } else {
                    return log_vs_fail("ac_sz", static_cast<std::uint32_t>(ac->words.size()));
                }
                const std::uint64_t byte_off = idx_lin->const_off * buf_vars[bvar].elem_stride + comp * 4u;
                const std::uint64_t v_stride = idx_lin->vertex_mul * buf_vars[bvar].elem_stride;
                const std::uint64_t i_stride = idx_lin->instance_mul * buf_vars[bvar].elem_stride;
                if (byte_off > UINT32_MAX - 4u || v_stride > UINT32_MAX || i_stride > UINT32_MAX) {
                    return log_vs_fail("off");
                }
                return MetalVertexOutputLod{
                    false, also_zero, 0.0f,
                    MetalGraphicsDynamicLod{
                        buf_vars[bvar].set, buf_vars[bvar].binding,
                        static_cast<std::uint32_t>(byte_off),
                        cast_kind.value_or(buf_vars[bvar].elem_kind),
                        scale, bias, -1e30f, 1e30f, MetalGraphicsDynamicLod::RoundOp::None, 0u, 0u,
                        bit_offset, bit_count,
                        static_cast<std::uint32_t>(v_stride),
                        static_cast<std::uint32_t>(i_stride),
                    },
                };
            } else {
                return log_vs_fail("op", dop);
            }
        }
        return std::nullopt;
    };
    return resolve_expr(resolve_expr, cur, vec_comp, scale, bias, also_zero, cast_kind, bit_offset, bit_count, 0);
}

} // namespace armgt
