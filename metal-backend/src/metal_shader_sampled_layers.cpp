#include "armgt/metal_backend.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "metal_spirv_module.h"

#include <spirv_cross/GLSL.std.450.h>

#include <algorithm>
#include <bit>
#include <cmath>

namespace armgt {
namespace {
using namespace spirv;

std::optional<Id> Literal(const Module& m, Id id) {
    const auto* def = m.definitions[id];
    if (!def || m.ScalarType(def->type) != Scalar::Bits32) return {};
    if (def->Op() == SpvOpConstantNull) return 0;
    if (def->Op() == SpvOpConstant && def->words.size() == 4) return def->words[3];
    return {};
}

bool FloatLiteral(const Module& m, Id id, float value) {
    const auto* def = m.definitions[id];
    return def && m.Definition(def->type, SpvOpTypeFloat) &&
           Literal(m, id) == std::bit_cast<Id>(value);
}

bool IsFloat32(const Module& m, Id type) {
    return m.Definition(type, SpvOpTypeFloat) && m.ScalarType(type) == Scalar::Bits32;
}

Id ConstructedComponent(const Module& m, Id id, Id component) {
    const auto* construct = m.Definition(id, SpvOpCompositeConstruct);
    const auto* type = construct ? m.Definition(construct->type, SpvOpTypeVector) : nullptr;
    if (!type || component >= type->words[3] || construct->words.size() != 3 + type->words[3]) return 0;
    const auto value = construct->words[3 + component];
    const auto* definition = m.definitions[value];
    return definition && definition->type == type->words[2] ? value : 0;
}

// Recover z from the cube lowering z - 2*floor(z/8).
Id CubeSlot(const Module& m, Id layer) {
    const auto* fma = m.Definition(layer, SpvOpExtInst);
    if (!fma || fma->extended_set != SPV_EXT_INST_TYPE_GLSL_STD_450 || fma->words.size() != 8 ||
        fma->words[4] != GLSLstd450Fma || !FloatLiteral(m, fma->words[6], -2)) return 0;
    const auto* floor = m.Definition(fma->words[5], SpvOpExtInst);
    if (!floor || floor->extended_set != SPV_EXT_INST_TYPE_GLSL_STD_450 ||
        floor->words.size() != 6 || floor->words[4] != GLSLstd450Floor) return 0;
    const auto* div = m.Definition(floor->words[5], SpvOpFDiv);
    return div && div->words[3] == fma->words[7] && FloatLiteral(m, div->words[4], 8) ? div->words[3] : 0;
}

// A true successor with exactly one incoming edge cannot execute when that edge
// tests a missing buffer. The original shader and its validity checks stay intact.
std::vector<bool> UnreachableBufferReads(const Module& m, std::uint64_t nulls) {
    std::vector<bool> masks(m.definitions.size()), impossible(m.definitions.size());
    std::vector<Id> incoming(m.definitions.size());
    Id aux = 0, valid_member = 0;
    bool matched = false;
    for (const auto& i : m.instructions) {
        if (i.Op() != SpvOpVariable || i.words[3] != SpvStorageClassPushConstant) continue;
        if (aux) return {};
        aux = i.result;
        const auto* ptr = m.Definition(i.type, SpvOpTypePointer);
        const auto* structure = ptr ? m.Definition(ptr->words[3], SpvOpTypeStruct) : nullptr;
        if (!structure) return {};
        for (const auto& decoration : m.instructions) {
            const auto w = decoration.words;
            if (decoration.Op() != SpvOpMemberDecorate || w.size() != 5 || w[1] != structure->result ||
                w[3] != SpvDecorationOffset || w[4] != offsetof(MetalShadGtAuxData, valid_buffers) ||
                w[2] >= structure->words.size() - 2) continue;
            const auto* vec = m.Definition(structure->words[2 + w[2]], SpvOpTypeVector);
            const auto* element = vec ? m.Definition(vec->words[2], SpvOpTypeInt) : nullptr;
            if (!element || vec->words[3] != 2 || element->words[2] != 32 || element->words[3]) return {};
            valid_member = w[2];
            matched = true;
        }
    }
    if (!matched) return {};
    for (const auto& i : m.instructions) {
        const auto w = i.words;
        if (i.Op() == SpvOpBitwiseAnd) {
            const auto* load = m.Definition(w[3], SpvOpLoad);
            const auto mask = Literal(m, w[4]);
            const auto* chain = load ? m.Definition(load->words[3], SpvOpAccessChain) : nullptr;
            if (mask && chain && chain->words.size() == 6 && chain->words[3] == aux &&
                Literal(m, chain->words[4]) == valid_member) {
                const auto lane = Literal(m, chain->words[5]);
                if (lane && *lane < 2 && ((*mask & ~(nulls >> (*lane * 32))) == 0)) masks[i.result] = true;
            }
        } else if (i.Op() == SpvOpINotEqual && masks[w[3]] && Literal(m, w[4]) == 0) {
            masks[i.result] = true;
        } else if (i.Op() == SpvOpLogicalAnd && (masks[w[3]] || masks[w[4]])) {
            masks[i.result] = true;
        } else if (i.Op() == SpvOpBranchConditional) {
            ++incoming[w[2]];
            ++incoming[w[3]];
            if (masks[w[1]]) impossible[w[2]] = true;
        } else if (i.Op() == SpvOpBranch) {
            ++incoming[w[1]];
        } else if (i.Op() == SpvOpSwitch) {
            for (const auto pos : i.id_operands) if (pos >= 2) ++incoming[w[pos]];
        }
    }
    for (Id i = 0; i < impossible.size(); ++i) impossible[i] = impossible[i] && incoming[i] == 1;
    return impossible;
}

class LayerBounds {
public:
    LayerBounds(const Module& m, const std::vector<bool>& impossible)
        : m(m), impossible(impossible), memo(m.definitions.size()), visited(m.definitions.size()) {}

    // Every represented value is an exact, non-negative integer small enough
    // to survive both full and relaxed shader floating-point precision.
    std::optional<Id> Upper(Id id, unsigned depth = 0) {
        if (visited[id] || depth > 48) return memo[id];
        visited[id] = true;
        return memo[id] = Evaluate(id, depth);
    }

private:
    std::optional<Id> Evaluate(Id id, unsigned depth) {
        const auto* def = m.definitions[id];
        if (!def || m.ScalarType(def->type) != Scalar::Bits32) return {};
        if (const auto bits = Literal(m, id)) {
            if (m.Definition(def->type, SpvOpTypeFloat)) {
                const float f = std::bit_cast<float>(*bits);
                if (f >= 0 && f <= kExactInteger && std::floor(f) == f) return static_cast<Id>(f);
            } else if (*bits <= kExactInteger) return *bits;
            return {};
        }
        const auto w = def->words;
        const auto upper = [&](Id arg) { return Upper(arg, depth + 1); };
        switch (def->Op()) {
        case SpvOpPhi: {
            std::optional<Id> max;
            for (std::size_t pos = 3; pos + 1 < w.size(); pos += 2) {
                if (impossible[w[pos + 1]]) continue;
                const auto bound = upper(w[pos]);
                if (!bound) return {};
                max = std::max(max.value_or(0), *bound);
            }
            return max;
        }
        case SpvOpConvertSToF:
        case SpvOpConvertUToF: return upper(w[3]);
        case SpvOpBitwiseAnd: {
            const auto a = upper(w[3]), b = upper(w[4]);
            if (a && b) return std::min(*a, *b);
            return a ? a : b;
        }
        case SpvOpSelect: {
            const auto a = upper(w[4]), b = upper(w[5]);
            if (a && b) return std::max(*a, *b);
            break;
        }
        case SpvOpCompositeExtract: {
            if (w.size() == 5) return upper(ConstructedComponent(m, w[3], w[4]));
            break;
        }
        case SpvOpFAdd:
        case SpvOpFMul: {
            const auto a = upper(w[3]), b = upper(w[4]);
            if (a && b) {
                const auto bound = def->Op() == SpvOpFAdd ? *a + *b : *a * *b;
                if (bound <= kExactInteger) return bound;
            }
            break;
        }
        case SpvOpExtInst: {
            const auto face = upper(CubeSlot(m, id));
            if (!face) break;
            const auto cube = *face / 8;
            const auto last_face = *face % 8;
            // The final face of the previous eight-slot block can exceed face zero.
            return cube * 6 + (cube ? std::max(last_face, 1u) : last_face);
        }
        default: break;
        }
        return {};
    }
    const Module& m;
    const std::vector<bool>& impossible;
    std::vector<std::optional<Id>> memo;
    std::vector<bool> visited;
    static constexpr Id kExactInteger = 2048;
};

bool ObservesArraySize(const Module& m, Id query) {
    std::vector<std::pair<Id, Id>> work{{query, 2}}; // Layer count follows width and height.
    std::vector<std::uint8_t> visited(m.definitions.size());
    for (std::size_t i = 0; i < work.size(); ++i) {
        if (work.size() > 128) return true;
        const auto [id, component] = work[i];
        if (visited[id] & (1u << component)) continue;
        visited[id] |= 1u << component;
        for (const auto& use : m.instructions) {
            for (const auto operand : use.id_operands) {
                const auto w = use.words;
                if (w[operand] != id) continue;
                switch (use.Op()) {
                case SpvOpName:
                case SpvOpDecorate: break;
                case SpvOpCompositeExtract:
                    if (operand != 3 || w.size() != 5 || w[4] == component) return true;
                    break;
                case SpvOpCompositeConstruct: {
                    const auto* type = m.Definition(use.type, SpvOpTypeVector);
                    if (!type || type->words[3] > 4) return true;
                    Id offset = 0;
                    for (auto pos = 3; pos < operand; ++pos) {
                        const auto* value = m.definitions[w[pos]];
                        if (!value) return true;
                        const auto* vector = m.Definition(value->type, SpvOpTypeVector);
                        offset += vector ? vector->words[3] : 1;
                    }
                    if (offset + component >= type->words[3]) return true;
                    work.emplace_back(use.result, offset + component);
                    break;
                }
                case SpvOpPhi:
                    if (operand < 3 || operand % 2 == 0) return true;
                    work.emplace_back(use.result, component);
                    break;
                default: return true;
                }
            }
        }
    }
    return false;
}

enum class ArraySize { Preserved, MayShrink };

bool CanParse(Words code) {
    return code.size() >= 5 && code.size() <= 262144 && code[0] == SpvMagicNumber &&
           code[3] != 0 && code[3] <= 65536;
}

template <typename CheckLayer>
bool CheckImageSamples(const Module& m, Id set, Id binding, ArraySize size, CheckLayer check_layer) {
    const auto root = DescriptorVariable(m, set, binding);
    const auto* variable = m.Definition(root, SpvOpVariable);
    const auto* ptr = variable ? m.Definition(variable->type, SpvOpTypePointer) : nullptr;
    const auto* type = ptr ? m.Definition(ptr->words[3], SpvOpTypeImage) : nullptr;
    if (!type || ptr->words[2] != SpvStorageClassUniformConstant || type->words[3] != SpvDim2D ||
        type->words[4] != 0 || type->words[5] != 1 || type->words[6] || type->words[7] != 1) return false;

    // Inventory image aliases before checking uses, including uses before an alias's definition.
    std::vector<bool> tracked(m.definitions.size());
    tracked[root] = true;
    for (const auto& ins : m.instructions)
        if (ins.Op() == SpvOpLoad && ins.words[3] == root) tracked[ins.result] = true;
    for (const auto& ins : m.instructions)
        if (ins.Op() == SpvOpSampledImage && tracked[ins.words[3]]) tracked[ins.result] = true;

    for (const auto& ins : m.instructions) {
        const auto w = ins.words;
        const auto op = ins.Op();
        if (op == SpvOpEntryPoint || op == SpvOpName || op == SpvOpDecorate) continue;
        for (const auto operand : ins.id_operands) {
            if (!tracked[w[operand]]) continue;
            if (operand != 3) return false;
            switch (op) {
            case SpvOpLoad:
            case SpvOpSampledImage:
                if (!tracked[ins.result]) return false;
                break;
            case SpvOpImageQueryLevels: break;
            case SpvOpImageQuerySize:
            case SpvOpImageQuerySizeLod:
                if (size == ArraySize::MayShrink && ObservesArraySize(m, ins.result)) return false;
                break;
            case SpvOpImageSampleImplicitLod:
            case SpvOpImageSampleExplicitLod: {
                const auto* coord = m.Definition(w[4], SpvOpCompositeConstruct);
                const auto* vec = coord ? m.Definition(coord->type, SpvOpTypeVector) : nullptr;
                if (!vec || vec->words[3] != 3 || !IsFloat32(m, vec->words[2])) return false;
                const auto layer = ConstructedComponent(m, w[4], 2);
                if (!layer || !check_layer(layer)) return false;
                break;
            }
            default: return false;
            }
        }
    }
    return true;
}

class CubeSelectorProof {
public:
    explicit CubeSelectorProof(const Module& m)
        : m(m), selector_memo(m.definitions.size()), visited(m.definitions.size()),
          reachable(m.definitions.size()), bounds(m, reachable) {}

    std::optional<MetalSampledCubeSelector> Sample(Id layer) {
        // The largest packed cube slot is 8*255+5, an exact float even at
        // relaxed precision. The remapped face stays in [6*s, 6*s+5].
        auto slot = CubeSlot(m, layer);
        const auto* extract = m.Definition(slot, SpvOpCompositeExtract);
        if (extract && extract->words.size() == 5)
            slot = ConstructedComponent(m, extract->words[3], extract->words[4]);
        const auto* add = m.Definition(slot, SpvOpFAdd);
        if (!add || !IsFloat32(m, add->type)) return {};
        for (const auto operand : {3, 4}) {
            const auto* scaled = m.Definition(add->words[operand], SpvOpFMul);
            if (!scaled || !IsFloat32(m, scaled->type)) continue;
            const auto face = bounds.Upper(add->words[7 - operand]);
            if (!face || *face >= MetalSampledCubeSelector::faces_per_selector) continue;
            if (FloatLiteral(m, scaled->words[4], 8)) return Selector(scaled->words[3], 0);
            if (FloatLiteral(m, scaled->words[3], 8)) return Selector(scaled->words[4], 0);
        }
        return {};
    }

private:
    std::optional<MetalSampledCubeSelector> FlatInput(Id variable, Id component, bool vector) const {
        const auto* input = m.Definition(variable, SpvOpVariable);
        if (!input || input->words[3] != SpvStorageClassInput) return {};
        const auto* ptr = m.Definition(input->type, SpvOpTypePointer);
        if (!ptr || ptr->words[2] != SpvStorageClassInput) return {};
        if (vector) {
            const auto* type = m.Definition(ptr->words[3], SpvOpTypeVector);
            if (!type || !IsFloat32(m, type->words[2]) || component >= type->words[3]) return {};
        } else if (!IsFloat32(m, ptr->words[3])) {
            return {};
        }

        bool flat = false;
        std::optional<Id> location;
        Id offset = 0;
        for (const auto& decoration : m.instructions) {
            const auto w = decoration.words;
            if (decoration.Op() != SpvOpDecorate || w[1] != variable) continue;
            switch (w[2]) {
            case SpvDecorationLocation: location = w[3]; break;
            case SpvDecorationComponent: offset = w[3]; break;
            case SpvDecorationFlat: flat = true; break;
            case SpvDecorationBuiltIn:
            case SpvDecorationPerVertexKHR: return {};
            default: break;
            }
        }
        if (!flat || !location || offset > 3 || component > 3 - offset) return {};
        return MetalSampledCubeSelector{*location, offset + component};
    }

    std::optional<MetalSampledCubeSelector> Selector(Id id, unsigned depth) {
        if (depth > 48) return {};
        if (visited[id]) return selector_memo[id];
        visited[id] = true;
        return selector_memo[id] = Evaluate(id, depth);
    }

    std::optional<MetalSampledCubeSelector> Evaluate(Id id, unsigned depth) {
        const auto* def = m.definitions[id];
        if (!def || !IsFloat32(m, def->type)) return {};
        const auto w = def->words;
        const auto resolve = [&](Id value) { return Selector(value, depth + 1); };
        switch (def->Op()) {
        case SpvOpLoad: {
            const auto* access = m.Definition(w[3], SpvOpAccessChain);
            if (!access) return FlatInput(w[3], 0, false);
            if (access->words.size() != 5) return {};
            const auto lane = Literal(m, access->words[4]);
            return lane ? FlatInput(access->words[3], *lane, true) : std::nullopt;
        }
        case SpvOpCompositeExtract: {
            const auto* load = m.Definition(w[3], SpvOpLoad);
            if (load && w.size() == 5) return FlatInput(load->words[3], w[4], true);
            break;
        }
        case SpvOpConvertSToF: {
            const auto* rounded = m.Definition(w[3], SpvOpConvertFToS);
            const auto* integer = rounded ? m.Definition(rounded->type, SpvOpTypeInt) : nullptr;
            if (integer && integer->words[2] == 32) return resolve(rounded->words[3]);
            break;
        }
        case SpvOpFAdd:
            // Metal lowers P10/P20 to zero for a non-passthrough interpolant.
            if (FloatLiteral(m, w[4], 0)) return resolve(w[3]);
            if (FloatLiteral(m, w[3], 0)) return resolve(w[4]);
            break;
        case SpvOpSelect: {
            const auto first = resolve(w[4]);
            if (first && first == resolve(w[5])) return first;
            break;
        }
        default: break;
        }
        return {};
    }

    const Module& m;
    std::vector<std::optional<MetalSampledCubeSelector>> selector_memo;
    std::vector<bool> visited;
    const std::vector<bool> reachable;
    LayerBounds bounds;
};
} // namespace

void ProveMetalSampledLayerPrefixes(MetalVerifiedShaderStage& stage) {
    for (auto& image : stage.images) image.sampled_layer_prefix.reset();
    std::uint64_t nulls = 0;
    for (const auto& buffer : stage.buffers) {
        if (buffer.null_descriptor && buffer.shader_buffer_index.value_or(64) < 64)
            nulls |= std::uint64_t{1} << *buffer.shader_buffer_index;
    }
    if (!stage.bind_shadgt_aux_data ||
        std::ranges::none_of(stage.images, [](const auto& image) {
            return image.type == MetalGuestTextureType::Texture2DArray && !image.writable;
        })) return;
    const Words code = stage.program.spirv;
    if (!CanParse(code)) return;
    Module m{code, {}, std::vector<const Instruction*>(code[3])};
    if (!m.Parse()) return;
    const auto impossible = nulls ? UnreachableBufferReads(m, nulls) : std::vector<bool>(code[3]);
    if (impossible.empty()) return;
    LayerBounds bounds(m, impossible);
    for (auto& image : stage.images) {
        if (image.type != MetalGuestTextureType::Texture2DArray || image.writable) continue;
        std::optional<Id> highest;
        const auto safe = CheckImageSamples(m, image.descriptor_set, image.descriptor_binding,
                                            ArraySize::MayShrink, [&](Id layer) {
            const auto upper = bounds.Upper(layer);
            if (!upper) return false;
            highest = std::max(highest.value_or(0), *upper);
            return true;
        });
        if (safe && highest) image.sampled_layer_prefix = *highest + 1;
    }
}

std::optional<MetalSampledCubeSelector> ProveMetalSampledCubeSelector(Words code, Id set, Id binding) {
    if (!CanParse(code)) return {};
    Module m{code, {}, std::vector<const Instruction*>(code[3])};
    if (!m.Parse()) return {};
    bool fragment = false;
    for (const auto& ins : m.instructions) {
        if (ins.Op() != SpvOpEntryPoint) continue;
        if (fragment || ins.words[1] != SpvExecutionModelFragment) return {};
        fragment = true;
    }
    if (!fragment) return {};

    std::optional<MetalSampledCubeSelector> selector;
    CubeSelectorProof proof(m);
    if (!CheckImageSamples(m, set, binding, ArraySize::Preserved, [&](Id layer) {
            const auto candidate = proof.Sample(layer);
            if (!candidate || (selector && selector != candidate)) return false;
            selector = candidate;
            return true;
        }) || !selector) return {};

    using Context = std::unique_ptr<spv_context_t, decltype(&spvContextDestroy)>;
    const Context context(spvContextCreate(SPV_ENV_VULKAN_1_2), spvContextDestroy);
    if (!context || spvValidateBinary(context.get(), code.data(), code.size(), nullptr) != SPV_SUCCESS) return {};
    return selector;
}
} // namespace armgt
