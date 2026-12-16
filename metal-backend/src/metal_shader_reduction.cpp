#include "armgt/metal_shader_reduction.hpp"
#include "armgt/metal_guest_texture.hpp"
#include "metal_spirv_module.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv_cross/GLSL.std.450.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <map>
#include <set>

namespace armgt {
namespace {
using namespace spirv;

struct SampleSite {
    const Instruction* sample;
    Id image;
};

std::vector<SampleSite> FindSamples(const Module& module, Id sampler) {
    std::set<Id> loads, pairs;
    std::vector<SampleSite> sites;
    for (const auto& i : module.instructions) {
        if (i.Op() == SpvOpLoad && i.words[3] == sampler) loads.insert(i.result);
    }
    for (const auto& i : module.instructions) {
        if (i.Op() == SpvOpSampledImage && loads.contains(i.words[4])) pairs.insert(i.result);
    }
    for (const auto& i : module.instructions) {
        switch (i.Op()) {
        case SpvOpEntryPoint:
            if (i.words[1] != SpvExecutionModelFragment) return {};
            continue;
        case SpvOpName:
        case SpvOpDecorate:
            continue;
        default: break;
        }
        for (const auto operand : i.id_operands) {
            const auto id = i.words[operand];
            if (id == sampler) {
                if (i.Op() != SpvOpLoad || operand != 3) return {};
            } else if (loads.contains(id)) {
                if (i.Op() != SpvOpSampledImage || operand != 4) return {};
            } else if (pairs.contains(id)) {
                if (i.Op() != SpvOpImageSampleImplicitLod || operand != 3 ||
                    (i.words.size() != 5 && !(i.words.size() == 6 && i.words[5] == SpvImageOperandsMaskNone))) return {};
                const auto image = module.definitions[id]->words[3];
                const auto* value = module.definitions[image];
                const auto* type = value ? module.Definition(value->type, SpvOpTypeImage) : nullptr;
                if (!type || type->words[3] != SpvDim2D || type->words[4] != 0 || type->words[5] ||
                    type->words[6] || type->words[7] != 1 || !module.Definition(type->words[2], SpvOpTypeFloat)) return {};
                sites.push_back({&i, image});
            }
        }
    }
    return sites;
}

struct ReductionShader {
    Id next, f32{}, i32{}, f2{}, i2{}, f4{}, glsl{};
    std::vector<Id> declarations, body;
    std::map<std::pair<Id, Id>, Id> constants;

    static void Emit(std::vector<Id>& out, SpvOp op, std::initializer_list<Id> args) {
        out.push_back((static_cast<Id>(args.size() + 1) << 16) | op);
        out.insert(out.end(), args);
    }

    Id Constant(Id type, Id value) {
        const auto key = std::pair{type, value};
        if (const auto it = constants.find(key); it != constants.end()) return it->second;
        const Id result = next++;
        Emit(declarations, SpvOpConstant, {type, result, value});
        constants.emplace(key, result);
        return result;
    }

    Id Float(float value) { return Constant(f32, std::bit_cast<Id>(value)); }

    Id Op(SpvOp op, Id type, std::initializer_list<Id> args) {
        const Id result = next++;
        body.insert(body.end(), {(static_cast<Id>(args.size() + 3) << 16) | op, type, result});
        body.insert(body.end(), args);
        return result;
    }

    Id Math(GLSLstd450 op, Id type, std::initializer_list<Id> args) {
        const Id result = next++;
        body.insert(body.end(), {(static_cast<Id>(args.size() + 5) << 16) | SpvOpExtInst,
                                 type, result, glsl, static_cast<Id>(op)});
        body.insert(body.end(), args);
        return result;
    }

    Id Repeat(Id value) { return Op(SpvOpCompositeConstruct, f2, {value, value}); }

    Id Level(Id image, Id uv, Id mip, GLSLstd450 reduce) {
        const auto size = Op(SpvOpImageQuerySizeLod, i2, {image, mip});
        const auto scaled = Op(SpvOpFMul, f2, {uv, Op(SpvOpConvertSToF, f2, {size})});
        const auto half = Repeat(Float(0.5f));
        const auto position = Op(SpvOpFSub, f2, {scaled, half});
        // GCN uses eight fractional spatial bits. A zero-weight
        // neighbor must be excluded even if it would change the minimum or maximum.
        const auto units = Op(SpvOpVectorTimesScalar, f2, {position, Float(256.0f)});
        const auto rounded = Math(GLSLstd450Floor, f2, {Op(SpvOpFAdd, f2, {units, half})});
        const auto texel = Op(SpvOpVectorTimesScalar, f2, {rounded, Float(1.0f / 256)});
        const auto low = Op(SpvOpConvertFToS, i2, {Math(GLSLstd450Floor, f2, {texel})});
        const auto high = Op(SpvOpConvertFToS, i2, {Math(GLSLstd450Ceil, f2, {texel})});
        const auto fetch = [&](Id location) {
            const auto wrapped = Op(SpvOpSMod, i2, {location, size});
            return Op(SpvOpImageFetch, f4, {image, wrapped, SpvImageOperandsLodMask, mip});
        };
        const auto left = Math(reduce, f4, {fetch(low), fetch(Op(SpvOpVectorShuffle, i2, {low, high, 0, 3}))});
        const auto right = Math(reduce, f4, {fetch(Op(SpvOpVectorShuffle, i2, {low, high, 2, 1})), fetch(high)});
        return Math(reduce, f4, {left, right});
    }

    void Sample(const SampleSite& site, const MetalGuestSampler& sampler) {
        const auto& instruction = *site.sample;
        const auto uv = instruction.words[4];
        const auto lods = Op(SpvOpImageQueryLod, f2, {instruction.words[3], uv});
        const auto lod = Op(SpvOpCompositeExtract, f32, {lods, 1});
        const auto biased = Op(SpvOpFAdd, f32, {lod, Float(sampler.lod_bias)});
        const auto clamped = Math(GLSLstd450FClamp, f32, {biased, Float(sampler.min_lod), Float(sampler.max_lod)});
        const auto levels = Op(SpvOpImageQueryLevels, i32, {site.image});
        const auto last = Op(SpvOpISub, i32, {levels, Constant(i32, 1)});
        const auto view_lod = Math(GLSLstd450FMin, f32, {clamped, Op(SpvOpConvertSToF, f32, {last})});
        // GCN exposes eight fractional mip bits, including in its LOD clamps.
        const auto units = Op(SpvOpFMul, f32, {view_lod, Float(256)});
        const auto precise_lod = Op(SpvOpFMul, f32, {Math(GLSLstd450Floor, f32, {units}), Float(1.0f / 256)});
        const auto low = Op(SpvOpConvertFToS, i32, {Math(GLSLstd450Floor, f32, {precise_lod})});
        const auto high = Op(SpvOpConvertFToS, i32, {Math(GLSLstd450Ceil, f32, {precise_lod})});
        const auto wrapped = Math(GLSLstd450Fract, f2, {uv});
        const auto reduce = sampler.reduction == MetalGuestReduction::Minimum ? GLSLstd450FMin : GLSLstd450FMax;
        const auto a = Level(site.image, wrapped, low, reduce);
        const auto b = Level(site.image, wrapped, high, reduce);
        Emit(body, SpvOpExtInst, {f4, instruction.result, glsl, static_cast<Id>(reduce), a, b});
    }
};

} // namespace

bool MetalSamplerUsesOnly2DImages(std::span<const std::uint32_t> code, Id set, Id binding, bool require_explicit_lod) {
    if (code.size() < 5 || code[0] != SpvMagicNumber || code[3] > 65536) return false;
    Module module{code, {}, std::vector<const Instruction*>(code[3])};
    if (!module.Parse()) return false;
    const auto sampler = DescriptorVariable(module, set, binding);
    if (!sampler) return false;
    std::set<Id> loads;
    for (const auto& inst : module.instructions) {
        if (inst.Op() == SpvOpLoad && inst.words[3] == sampler) loads.insert(inst.result);
    }
    std::set<Id> pairs;
    for (const auto& inst : module.instructions) {
        if (inst.Op() == SpvOpName || inst.Op() == SpvOpDecorate || inst.Op() == SpvOpEntryPoint) continue;
        for (auto operand : inst.id_operands) {
            const auto id = inst.words[operand];
            if (id == sampler && (inst.Op() != SpvOpLoad || operand != 3)) return false;
            if (require_explicit_lod && pairs.contains(id) && (operand != 3 ||
                (inst.Op() != SpvOpImageSampleExplicitLod && inst.Op() != SpvOpImageSampleDrefExplicitLod))) {
                return false;
            }
            if (!loads.contains(id)) continue;
            if (inst.Op() != SpvOpSampledImage || operand != 4) return false;
            const auto* image = module.definitions[inst.words[3]];
            const auto* type = image ? module.Definition(image->type, SpvOpTypeImage) : nullptr;
            if (!type || type->words[3] != SpvDim2D) return false;
            pairs.insert(inst.result);
        }
    }
    return !pairs.empty();
}

bool EmulateMetalSamplerReduction(std::vector<std::uint32_t>& spirv, Id set, Id binding,
                                 const MetalGuestSampler& sampler) {
    if (sampler.reduction == MetalGuestReduction::WeightedAverage || !sampler.min_linear || !sampler.mag_linear ||
        sampler.mip_filter != MetalGuestMipFilter::Linear || sampler.anisotropy != 1 || sampler.depth_compare ||
        !std::ranges::all_of(sampler.address, [](auto mode) { return mode == MetalGuestClamp::Repeat; }) ||
        spirv.size() < 5 || spirv.size() > 262144 || spirv[0] != SpvMagicNumber || spirv[3] > 65536) return false;
    Module module{spirv, {}, std::vector<const Instruction*>(spirv[3])};
    if (!module.Parse()) return false;
    const auto root = DescriptorVariable(module, set, binding);
    if (!root) return false;
    const auto sites = FindSamples(module, root);
    if (sites.empty() || sites.size() > 64) return false;

    ReductionShader shader{spirv[3]};
    bool image_query = false;
    const Instruction* first_function = nullptr;
    const Instruction* memory_model = nullptr;
    constexpr char glsl_name[] = "GLSL.std.450";
    for (const auto& i : module.instructions) {
        if (i.Op() == SpvOpCapability && i.words[1] == SpvCapabilityImageQuery) image_query = true;
        if (i.Op() == SpvOpExtInstImport && i.words.subspan(2).size_bytes() >= sizeof(glsl_name) &&
            std::memcmp(i.words.data() + 2, glsl_name, sizeof(glsl_name)) == 0) shader.glsl = i.result;
        if (i.Op() == SpvOpMemoryModel) memory_model = &i;
        if (i.Op() == SpvOpFunction && !first_function) first_function = &i;
        if (i.Op() == SpvOpTypeFloat && i.words[2] == 32) shader.f32 = i.result;
        if (i.Op() == SpvOpTypeInt && i.words[2] == 32 && i.words[3] == 1) shader.i32 = i.result;
        if (i.Op() == SpvOpTypeVector) {
            if (i.words[2] == shader.f32 && i.words[3] == 2) shader.f2 = i.result;
            if (i.words[2] == shader.f32 && i.words[3] == 4) shader.f4 = i.result;
            if (i.words[2] == shader.i32 && i.words[3] == 2) shader.i2 = i.result;
        }
    }
    if (!first_function || !memory_model || !shader.f2 || !shader.f4) return false;
    if (!shader.i32) {
        shader.i32 = shader.next++;
        ReductionShader::Emit(shader.declarations, SpvOpTypeInt, {shader.i32, 32, 1});
    }
    if (!shader.i2) {
        shader.i2 = shader.next++;
        ReductionShader::Emit(shader.declarations, SpvOpTypeVector, {shader.i2, shader.i32, 2});
    }
    const bool import = !shader.glsl;
    if (import) shader.glsl = shader.next++;
    std::map<Id, const SampleSite*> replacements;
    for (const auto& site : sites) {
        const auto* coord = module.definitions[site.sample->words[4]];
        if (!coord || coord->type != shader.f2 || site.sample->type != shader.f4) return false;
        replacements.emplace(site.sample->result, &site);
    }
    std::vector<Id> code(spirv.begin(), spirv.begin() + 5);
    if (!image_query) ReductionShader::Emit(code, SpvOpCapability, {SpvCapabilityImageQuery});
    std::size_t constants_at = 0;
    for (const auto& i : module.instructions) {
        if (&i == memory_model && import) {
            std::array<Id, (sizeof(glsl_name) + 3) / 4> name{};
            std::memcpy(name.data(), glsl_name, sizeof(glsl_name));
            code.insert(code.end(), {(static_cast<Id>(name.size() + 2) << 16) | SpvOpExtInstImport, shader.glsl});
            code.insert(code.end(), name.begin(), name.end());
        }
        if (&i == first_function) constants_at = code.size();
        if (const auto it = replacements.find(i.result); it != replacements.end()) {
            shader.Sample(*it->second, sampler);
            code.insert(code.end(), shader.body.begin(), shader.body.end());
            shader.body.clear();
        } else {
            code.insert(code.end(), i.words.begin(), i.words.end());
        }
    }
    code.insert(code.begin() + constants_at, shader.declarations.begin(), shader.declarations.end());
    code[3] = shader.next;
    if (!spvtools::SpirvTools(SPV_ENV_VULKAN_1_2).Validate(code)) return false;
    spirv = std::move(code);
    return true;
}

} // namespace armgt
