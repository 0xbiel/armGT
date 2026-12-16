#include "armgt/metal_shader_buffer_bounds.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "metal_selector_proofs.h"
#include "test_check.hpp"

#include <spirv-tools/libspirv.h>
#include <spirv_cross/spirv.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view kShader = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %target %flat
OpExecutionMode %main OriginUpperLeft
OpDecorate %array ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %target DescriptorSet 0
OpDecorate %target Binding 1
OpDecorate %target NonWritable
OpDecorate %flat DescriptorSet 0
OpDecorate %flat Binding 7
OpDecorate %flat NonWritable
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%array = OpTypeRuntimeArray %uint
%block = OpTypeStruct %array
%pbuffer = OpTypePointer StorageBuffer %block
%puint = OpTypePointer StorageBuffer %uint
%fn = OpTypeFunction %void
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%last = OpConstant %uint 15
%stride = OpConstant %uint 16
%target = OpVariable %pbuffer StorageBuffer
%flat = OpVariable %pbuffer StorageBuffer
%main = OpFunction %void None %fn
%entry = OpLabel
%limit_ptr = OpAccessChain %puint %flat %zero %zero
%limit = OpLoad %uint %limit_ptr
%ignored_ptr = OpAccessChain %puint %flat %zero %one
%ignored = OpLoad %uint %ignored_ptr
OpBranch %head
%head = OpLabel
%i = OpPhi %uint %zero %entry %next %continue
%active = OpULessThan %bool %i %limit
OpLoopMerge %merge %continue None
OpBranchConditional %active %work %merge
%work = OpLabel
%base = OpIMul %uint %i %stride
%last_word = OpIAdd %uint %base %last
%word_ptr = OpAccessChain %puint %target %zero %last_word
%word = OpLoad %uint %word_ptr
OpBranch %continue
%continue = OpLabel
%next = OpIAdd %uint %i %one
OpBranch %head
%merge = OpLabel
OpReturn
OpFunctionEnd

)";

std::vector<std::uint32_t> Assemble(std::string_view text) {
    using Context = std::unique_ptr<spv_context_t, decltype(&spvContextDestroy)>;
    const Context context(spvContextCreate(SPV_ENV_VULKAN_1_2), spvContextDestroy);
    ARMGT_CHECK(context);
    spv_binary binary = nullptr;
    ARMGT_CHECK(spvTextToBinary(context.get(), text.data(), text.size(), &binary, nullptr) == SPV_SUCCESS);
    std::vector<std::uint32_t> words(binary->code, binary->code + binary->wordCount);
    spvBinaryDestroy(binary);
    return words;
}

std::vector<std::uint32_t> ReadWords(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto bytes = input.tellg();
    ARMGT_CHECK(bytes > 0 && bytes % sizeof(std::uint32_t) == 0);
    std::vector<std::uint32_t> words(bytes / sizeof(std::uint32_t));
    input.seekg(0);
    ARMGT_CHECK(input.read(reinterpret_cast<char*>(words.data()), bytes));
    return words;
}

void CheckBounds(std::span<const std::uint32_t> module, std::span<std::uint32_t> flat, std::size_t count_dword) {
    const auto prove = [&](std::span<const std::uint32_t> inputs) {
        return armgt::ProveMetalShaderBufferExtent(module, 0, 1, 0, 7, inputs);
    };
    const auto original = prove(flat);
    ARMGT_CHECK(flat[count_dword] == 4 && original && original->byte_size == 256);
    ARMGT_CHECK(std::ranges::any_of(original->flat_words, [&](const auto& word) {
        return word.offset == count_dword && word.value == 4;
    }));
    std::vector<std::uint32_t> changed(flat.size());
    std::ranges::transform(flat, changed.begin(), [](auto word) { return ~word; });
    for (const auto& word : original->flat_words) {
        ARMGT_CHECK(word.offset < flat.size() && flat[word.offset] == word.value);
        changed[word.offset] = word.value;
    }
    const auto changed_unobserved = prove(changed);
    ARMGT_CHECK(changed_unobserved && changed_unobserved->byte_size == original->byte_size);
    ARMGT_CHECK(!prove({}));
    flat[count_dword] = 8;
    const auto larger = prove(flat);
    ARMGT_CHECK(larger && larger->byte_size == 512);
}

std::vector<std::uint32_t> GuardedShader() {
    auto text = std::string{kShader};
    text.insert(text.find("%target = OpVariable"), "%bad_value = OpConstantNull %uint\n");
    text.insert(text.find("%word_ptr ="), R"(
%size = OpArrayLength %uint %target 0
%in_bounds = OpULessThan %bool %last_word %size
OpSelectionMerge %loaded None
OpBranchConditional %in_bounds %read %outside
%read = OpLabel
)");
    text.insert(text.find("OpBranch %continue"), R"(
OpBranch %loaded
%outside = OpLabel
OpBranch %loaded
%loaded = OpLabel
%value = OpPhi %uint %word %read %bad_value %outside
)");
    return Assemble(text);
}

void CheckLoopReadExtent() {
    const auto prove = [](const auto& words) {
        return armgt::ProveMetalShaderLoopReadExtent(words, 0, 1, 0, 7, 2);
    };
    for (const auto& words : {Assemble(kShader), GuardedShader()}) {
        const auto bound = prove(words);
        ARMGT_CHECK(bound && bound->byte_size == 512 && bound->flat_words.empty());
        ARMGT_CHECK(bound->max_flat_word && bound->max_flat_word->offset == 0 &&
                    bound->max_flat_word->value == 8);
        ARMGT_CHECK(!armgt::ProveMetalShaderLoopReadExtent(words, 0, 1, 0, 7, 0));
        ARMGT_CHECK(!armgt::ProveMetalShaderLoopReadExtent(words, 0, 1, 0, 1, 2));
    }
    // Two tables driven by one draw-varying count have different footprints.
    auto pair = std::string{kShader};
    pair.insert(pair.find("OpExecutionMode") - 1, " %second");
    pair.insert(pair.find("%void ="), "OpDecorate %second DescriptorSet 0\n"
        "OpDecorate %second Binding 4\nOpDecorate %second NonWritable\n");
    pair.insert(pair.find("%target = OpVariable"), "%second = OpVariable %pbuffer StorageBuffer\n");
    pair.insert(pair.find("OpBranch %continue"), "%second_ptr = OpAccessChain %puint %second %zero %i\n"
        "%second_word = OpLoad %uint %second_ptr\n");
    std::array targets{armgt::MetalShaderLoopTarget{0, 4}, armgt::MetalShaderLoopTarget{0, 1}};
    armgt::ProveMetalShaderLoopReadExtents(Assemble(pair), targets, 0, 7, 2);
    ARMGT_CHECK(targets[0].extent && targets[0].extent->byte_size == 32);
    ARMGT_CHECK(targets[1].extent && targets[1].extent->byte_size == 512);
    ARMGT_CHECK(targets[0].extent->max_flat_word && targets[0].extent->max_flat_word->value == 8);
    // An unknown offset on one table must clear its old bound and preserve the other proof.
    pair.replace(pair.find("%i\n%second_word"), 2, "%ignored");
    armgt::ProveMetalShaderLoopReadExtents(Assemble(pair), targets, 0, 7, 2);
    ARMGT_CHECK(!targets[0].extent && targets[1].extent && targets[1].extent->byte_size == 512);
    armgt::ProveMetalShaderLoopReadExtents({}, targets, 0, 7, 2);
    ARMGT_CHECK(!targets[0].extent && !targets[1].extent);
    // A non-monotone index peaks at count one. Proving just the final
    // count would silently omit the last read at dword 8191.
    auto middle = std::string{kShader};
    middle.insert(middle.find("%target = OpVariable"), "%large = OpConstant %uint 8191\n");
    middle.insert(middle.find("%word_ptr ="), "%test = OpIEqual %bool %limit %one\n"
        "%index = OpSelect %uint %test %large %last_word\n");
    middle.replace(middle.find("%zero %last_word"), 16, "%zero %index");
    const auto peak = prove(Assemble(middle));
    ARMGT_CHECK(peak && peak->byte_size == 32768);
    // Unknown data influencing the address must defeat the whole proof.
    auto dynamic = std::string{kShader};
    dynamic.replace(dynamic.find("%base %last"), 11, "%base %ignored");
    ARMGT_CHECK(!prove(Assemble(dynamic)));
    auto escape = std::string{kShader};
    escape.insert(escape.find("%limit_ptr ="), "%size = OpArrayLength %uint %target 0\n"
        "%escaped = OpIAdd %uint %size %one\n");
    ARMGT_CHECK(!prove(Assemble(escape)));
}

void CheckComputeReadExtent() {
    // Two independent address calculations. One depends on the dispatch
    // size and the other on a loop that compares before incrementing.
    const std::string source = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %target %group
OpExecutionMode %main LocalSize 4 4 1
OpDecorate %array ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %target DescriptorSet 0
OpDecorate %target Binding 1
OpDecorate %target NonWritable
OpDecorate %group BuiltIn WorkgroupId
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%v3 = OpTypeVector %uint 3
%pv = OpTypePointer Input %v3
%array = OpTypeRuntimeArray %uint
%block = OpTypeStruct %array
%pbuffer = OpTypePointer StorageBuffer %block
%puint = OpTypePointer StorageBuffer %uint
%fn = OpTypeFunction %void
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%last = OpConstant %uint 7
%stride = OpConstant %uint 12
%target = OpVariable %pbuffer StorageBuffer
%group = OpVariable %pv Input
%main = OpFunction %void None %fn
%entry = OpLabel
%groups = OpLoad %v3 %group
%z = OpCompositeExtract %uint %groups 2
%offset = OpIMul %uint %z %stride
%index = OpShiftRightLogical %uint %offset %two
%size = OpArrayLength %uint %target 0
%ok = OpULessThan %bool %index %size
OpSelectionMerge %start None
OpBranchConditional %ok %load %start
%load = OpLabel
%address = OpAccessChain %puint %target %zero %index
%x = OpLoad %uint %address
OpBranch %start
%start = OpLabel
OpBranch %head
%head = OpLabel
%i = OpPhi %uint %zero %start %next %continue
OpLoopMerge %merge %continue None
OpBranch %work
%work = OpLabel
%base = OpShiftLeftLogical %uint %i %two
%last_word = OpIAdd %uint %base %one
%word_ptr = OpAccessChain %puint %target %zero %last_word
%word = OpLoad %uint %word_ptr
%next = OpIAdd %uint %i %one
%active = OpSLessThan %bool %i %last
OpBranch %continue
%continue = OpLabel
OpBranchConditional %active %head %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
)";
    const auto proof = [&](const std::string& code, std::uint32_t z = 2) {
        return armgt::ProveMetalComputeReadExtent(Assemble(code), 0, 1, {12, 16, z});
    };
    const auto extent = [&](const std::string& code, std::uint32_t z = 2) -> std::optional<std::uint64_t> {
        const auto result = proof(code, z);
        if (!result) return std::nullopt;
        return result->byte_size;
    };
    const auto change = [&](std::string_view old, std::string_view text) {
        auto code = source;
        const auto pos = code.find(old);
        ARMGT_CHECK(pos != std::string::npos);
        return code.replace(pos, old.size(), text);
    };
    ARMGT_CHECK(extent(source) == 120);
    // The loop is larger than the first grid-dependent read. Both reads
    // still contribute to the conditions under which the proof is valid.
    const auto depth = proof(source);
    ARMGT_CHECK(depth && depth->Covers({4096, 4096, 2}) && !depth->Covers({1, 1, 3}));
    ARMGT_CHECK(!depth->Covers({1, 0, 2}));
    const auto width = proof(change("%groups 2", "%groups 0"));
    ARMGT_CHECK(width && width->Covers({12, 65535, 65535}) && !width->Covers({13, 1, 1}));
    const auto both = proof(change("%offset = OpIMul %uint %z %stride",
        "%y = OpCompositeExtract %uint %groups 1\n"
        "%yz = OpIAdd %uint %y %z\n"
        "%offset = OpIMul %uint %yz %stride"));
    ARMGT_CHECK(both && both->Covers({60, 16, 2}));
    ARMGT_CHECK(!both->Covers({1, 17, 1}) && !both->Covers({1, 1, 3}));
    ARMGT_CHECK(extent(source, 16) == 184);
    ARMGT_CHECK(extent(change("%uint 7\n", "%uint 15\n")) == 248);
    ARMGT_CHECK(extent(change("OpSLessThan", "OpULessThan")) == 120);
    ARMGT_CHECK(extent(change("%zero %start %next %continue", "%next %continue %zero %start")) == 120);
    ARMGT_CHECK(!extent(source, 0));
    ARMGT_CHECK(!extent(source, UINT32_MAX));
    ARMGT_CHECK(!extent(change("WorkgroupId", "LocalInvocationId")));
    ARMGT_CHECK(!extent(change("OpIAdd %uint %i %one", "OpIAdd %uint %i %two")));
    ARMGT_CHECK(!extent(change("%bool %i %last", "%bool %i %z")));
    ARMGT_CHECK(!extent(change("%active %head %merge", "%active %merge %head")));
    ARMGT_CHECK(!extent(change("OpBranch %start", "%captured = OpIAdd %uint %size %one\nOpBranch %start")));
    ARMGT_CHECK(!extent(change("%x = OpLoad %uint %address", "OpStore %address %zero")));
    ARMGT_CHECK(!extent(change("%uint %i %two", "%uint %i %z")));
}

void CheckComputeCountWord() {
    const std::string source = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %target %params
OpExecutionMode %main LocalSize 32 1 1
OpDecorate %array ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %target DescriptorSet 0
OpDecorate %target Binding 1
OpDecorate %target NonWritable
OpDecorate %params DescriptorSet 0
OpDecorate %params Binding 3
OpDecorate %params NonWritable
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%array = OpTypeRuntimeArray %uint
%block = OpTypeStruct %array
%pbuffer = OpTypePointer StorageBuffer %block
%puint = OpTypePointer StorageBuffer %uint
%fn = OpTypeFunction %void
%true = OpConstantTrue %bool
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%shift = OpConstant %uint 5
%base = OpConstant %uint 96
%target = OpVariable %pbuffer StorageBuffer
%params = OpVariable %pbuffer StorageBuffer
%main = OpFunction %void None %fn
%entry = OpLabel
%ptr = OpAccessChain %puint %params %zero %two
%count = OpLoad %uint %ptr
OpBranch %head
%head = OpLabel
%i = OpPhi %uint %zero %entry %next %back
OpLoopMerge %exit %back None
OpBranch %check
%check = OpLabel
%less = OpULessThan %bool %i %count
%done = OpLogicalNot %bool %less
OpBranchConditional %done %exit %body
%body = OpLabel
%offset = OpShiftLeftLogical %uint %i %shift
%start = OpIAdd %uint %offset %base
%index = OpShiftRightLogical %uint %start %two
%last = OpIAdd %uint %index %one
%size = OpArrayLength %uint %target 0
%ok = OpULessThan %bool %last %size
OpSelectionMerge %join None
OpBranchConditional %ok %load %join
%load = OpLabel
%address = OpAccessChain %puint %target %zero %last
%word = OpLoad %uint %address
OpBranch %join
%join = OpLabel
%next = OpIAdd %uint %i %one
OpBranch %back
%back = OpLabel
OpBranchConditional %true %head %exit
%exit = OpLabel
OpReturn
OpFunctionEnd
)";
    constexpr std::array<std::uint32_t, 3> groups{1, 1, 1};
    const auto prove = [&](std::string code) {
        return armgt::ProveMetalComputeReadExtent(Assemble(code), 0, 1, groups);
    };
    const auto change = [&](std::string_view from, std::string_view to) {
        auto code = source;
        const auto pos = code.find(from);
        ARMGT_CHECK(pos != std::string::npos);
        return prove(code.replace(pos, from.size(), to));
    };
    const auto proof = prove(source);
    ARMGT_CHECK(proof && proof->count_word);
    ARMGT_CHECK((proof->count_word == armgt::MetalComputeCountWord{0, 3, 2}));
    ARMGT_CHECK(!proof->Covers(groups) && !proof->Resolve(groups));
    ARMGT_CHECK(proof->Resolve(groups, 0) == 104);
    ARMGT_CHECK(proof->Resolve(groups, 3) == 200);
    std::array<std::uint32_t, 3> flat{11, 22, 3};
    ARMGT_CHECK(proof->ResolveFlat(groups, 0, 3, flat) == 200);
    ARMGT_CHECK(!proof->ResolveFlat(groups, 0, 3, std::span{flat}.first(2)));
    ARMGT_CHECK(!proof->ResolveFlat(groups, 1, 3, flat));
    ARMGT_CHECK(!proof->ResolveFlat(groups, 0, 1, flat));
    flat[2] = 0;
    ARMGT_CHECK(proof->ResolveFlat(groups, 0, 3, flat) == 104);
    flat[2] = UINT32_MAX;
    ARMGT_CHECK(!proof->ResolveFlat(groups, 0, 3, flat));
    ARMGT_CHECK(proof->Resolve({4, 6, 3}, 40) == 1384);
    ARMGT_CHECK(!proof->Resolve({0, 1, 1}, 2));
    ARMGT_CHECK(!proof->Resolve(groups, UINT32_MAX));
    ARMGT_CHECK(!proof->Resolve(groups, 1u << 27));
    ARMGT_CHECK(proof->Resolve(groups, proof->max_count));
    ARMGT_CHECK(!proof->Resolve(groups, proof->max_count + 1));
    const auto direct = change("%done %exit %body", "%less %body %exit");
    ARMGT_CHECK(direct && direct->Resolve(groups, 3) == 200);
    const auto swapped = change("%zero %entry %next %back", "%next %back %zero %entry");
    ARMGT_CHECK(swapped && swapped->Resolve(groups, 3) == 200);
    const auto multiply = change("OpShiftLeftLogical %uint %i %shift", "OpIMul %uint %base %i");
    ARMGT_CHECK(multiply && multiply->Resolve(groups, 5) == 584);
    const auto partial = change("OpShiftLeftLogical %uint %i %shift", "OpIMul %uint %i %shift");
    ARMGT_CHECK(partial && partial->Resolve(groups, 5) == 144);
    ARMGT_CHECK(!change("OpShiftLeftLogical %uint %i %shift", "OpIMul %uint %i %i"));
    ARMGT_CHECK(!change("%params %zero %two", "%target %zero %two"));
    ARMGT_CHECK(!change("%params Binding 3", "%params Binding 1"));
    ARMGT_CHECK(!change("%true %head %exit", "%true %exit %head"));
    ARMGT_CHECK(!change("OpBranch %check", "OpBranchConditional %true %check %back"));
    ARMGT_CHECK(!change("OpDecorate %params NonWritable", ""));
    ARMGT_CHECK(!change("%done %exit %body", "%done %body %exit"));
    ARMGT_CHECK(!change("%i %count", "%count %i"));
    ARMGT_CHECK(!change("%i %one", "%i %two"));
    ARMGT_CHECK(!change("OpULessThan %bool %i", "OpSLessThan %bool %i"));
    ARMGT_CHECK(!change("%word = OpLoad %uint %address", "OpStore %address %one"));
    ARMGT_CHECK(!change("OpLoad %uint %ptr", "OpLoad %uint %ptr Volatile"));
    ARMGT_CHECK(!change("OpULessThan %bool %last %size", "OpULessThan %bool %size %last"));
}

void CheckSampledLayerPrefix() {
    std::string shader = R"(
OpCapability Shader
OpCapability ImageQuery
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %aux %image %sampler %input
OpExecutionMode %main OriginUpperLeft
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 56
OpDecorate %image DescriptorSet 0
OpDecorate %image Binding 2
OpDecorate %sampler DescriptorSet 0
OpDecorate %sampler Binding 3
OpDecorate %input Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%u2 = OpTypeVector %uint 2
%u3 = OpTypeVector %uint 3
%u4 = OpTypeVector %uint 4
%v3 = OpTypeVector %float 3
%v4 = OpTypeVector %float 4
%block = OpTypeStruct %u2
%paux = OpTypePointer PushConstant %block
%pword = OpTypePointer PushConstant %uint
%pin = OpTypePointer Input %float
%img = OpTypeImage %float 2D 0 1 0 1 Unknown
%samp = OpTypeSampler
%pair = OpTypeSampledImage %img
%pimg = OpTypePointer UniformConstant %img
%psamp = OpTypePointer UniformConstant %samp
%zero = OpConstant %uint 0
%no_shape = OpConstantNull %u4
%four = OpConstant %uint 4
%fzero = OpConstant %float 0
%one = OpConstant %float 1
%aux = OpVariable %paux PushConstant
%image = OpVariable %pimg UniformConstant
%sampler = OpVariable %psamp UniformConstant
%input = OpVariable %pin Input
%main = OpFunction %void None %fn
%entry = OpLabel
%ptr = OpAccessChain %pword %aux %zero %zero
%valid = OpLoad %uint %ptr
%bit = OpBitwiseAnd %uint %valid %four
%set = OpINotEqual %bool %bit %zero
OpSelectionMerge %merge None
OpBranchConditional %set %read %empty
%read = OpLabel
%dynamic = OpLoad %float %input
OpBranch %merge
%empty = OpLabel
OpBranch %merge
%merge = OpLabel
%layer = OpPhi %float %dynamic %read %one %empty
%coord = OpCompositeConstruct %v3 %fzero %fzero %layer
%tex = OpLoad %img %image
%s = OpLoad %samp %sampler
%sampled = OpSampledImage %pair %tex %s
%pixel = OpImageSampleImplicitLod %v4 %sampled %coord
OpReturn
OpFunctionEnd
)";
    armgt::MetalVerifiedShaderStage stage{};
    stage.bind_shadgt_aux_data = true;
    armgt::MetalVerifiedShaderBuffer buffer{};
    buffer.shader_buffer_index = 2;
    buffer.null_descriptor = true;
    stage.buffers.push_back(buffer);
    armgt::MetalVerifiedShaderImage image{};
    image.descriptor_binding = 2;
    image.type = armgt::MetalGuestTextureType::Texture2DArray;
    stage.images.push_back(image);
    stage.program.spirv = Assemble(shader);
    armgt::ProveMetalSampledLayerPrefixes(stage);
    ARMGT_CHECK(stage.images.front().sampled_layer_prefix == 2);
    stage.buffers.front().null_descriptor = false;
    armgt::ProveMetalSampledLayerPrefixes(stage);
    ARMGT_CHECK(!stage.images.front().sampled_layer_prefix);
    stage.buffers.front().null_descriptor = true;
    shader.insert(shader.find("OpReturn"), "%levels = OpImageQueryLevels %uint %tex\n");
    stage.program.spirv = Assemble(shader);
    armgt::ProveMetalSampledLayerPrefixes(stage);
    ARMGT_CHECK(stage.images.front().sampled_layer_prefix == 2);

    shader.insert(shader.find("OpReturn"), R"(
OpSelectionMerge %shape_block None
OpBranchConditional %set %query %missing
%query = OpLabel
%size = OpImageQuerySizeLod %u3 %tex %zero
%shape = OpCompositeConstruct %u4 %size %levels
OpBranch %shape_block
%missing = OpLabel
OpBranch %shape_block
%shape_block = OpLabel
%dimensions = OpPhi %u4 %shape %query %no_shape %missing
%mips = OpCompositeExtract %uint %dimensions 3
)");
    stage.program.spirv = Assemble(shader);
    armgt::ProveMetalSampledLayerPrefixes(stage);
    ARMGT_CHECK(stage.images.front().sampled_layer_prefix == 2);

    auto observes_layers = shader;
    observes_layers.insert(observes_layers.find("OpReturn"), "%layers = OpCompositeExtract %uint %dimensions 2\n");
    stage.program.spirv = Assemble(observes_layers);
    armgt::ProveMetalSampledLayerPrefixes(stage);
    ARMGT_CHECK(!stage.images.front().sampled_layer_prefix);

    shader.insert(shader.find("OpMemoryModel"), "%math = OpExtInstImport \"GLSL.std.450\"\n");
    shader.insert(shader.find("%aux = OpVariable"), R"(
%last_slot = OpConstant %float 1536
%eight = OpConstant %float 8
%minus_two = OpConstant %float -2
)");
    const auto phi = shader.find("%dynamic %read");
    shader.replace(phi, std::string_view("%dynamic").size(), "%last_slot");
    const auto coord = shader.find("%coord = OpCompositeConstruct %v3 %fzero %fzero %layer");
    shader.replace(coord, std::string_view("%coord = OpCompositeConstruct %v3 %fzero %fzero %layer").size(), R"(
%cube_slot = OpFDiv %float %layer %eight
%cube = OpExtInst %float %math Floor %cube_slot
%face = OpExtInst %float %math Fma %cube %minus_two %layer
%coord = OpCompositeConstruct %v3 %fzero %fzero %face)");
    stage.buffers.front().null_descriptor = false;
    stage.program.spirv = Assemble(shader);
    armgt::ProveMetalSampledLayerPrefixes(stage);
    ARMGT_CHECK(stage.images.front().sampled_layer_prefix == 1154);
}

void CheckSampledCubeSelector() {
    const std::string shader = R"(
OpCapability Shader
OpCapability ImageQuery
%math = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %image %sampler %selector
OpExecutionMode %main OriginUpperLeft
OpDecorate %image DescriptorSet 0
OpDecorate %image Binding 2
OpDecorate %sampler DescriptorSet 0
OpDecorate %sampler Binding 3
OpDecorate %selector Location 8
OpDecorate %selector Flat
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%true = OpConstantTrue %bool
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%u3 = OpTypeVector %uint 3
%v3 = OpTypeVector %float 3
%v4 = OpTypeVector %float 4
%pin = OpTypePointer Input %float
%pin4 = OpTypePointer Input %v4
%img = OpTypeImage %float 2D 0 1 0 1 Unknown
%samp = OpTypeSampler
%pair = OpTypeSampledImage %img
%pimg = OpTypePointer UniformConstant %img
%psamp = OpTypePointer UniformConstant %samp
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%fzero = OpConstant %float 0
%five = OpConstant %float 5
%six = OpConstant %float 6
%eight = OpConstant %float 8
%minus_two = OpConstant %float -2
%image = OpVariable %pimg UniformConstant
%sampler = OpVariable %psamp UniformConstant
%selector = OpVariable %pin4 Input
%main = OpFunction %void None %fn
%entry = OpLabel
%ptr = OpAccessChain %pin %selector %zero
%ptr_other = OpAccessChain %pin %selector %one
%p0 = OpLoad %float %ptr
%other = OpLoad %float %ptr_other
%p0_plus_p20 = OpFAdd %float %p0 %fzero
%selected = OpSelect %float %true %p0 %p0_plus_p20
%int_selector = OpConvertFToS %uint %selected
%float_selector = OpConvertSToF %float %int_selector
%packed_base = OpFMul %float %float_selector %eight
%face = OpSelect %float %true %fzero %five
%slot = OpFAdd %float %packed_base %face
%guest_coord = OpCompositeConstruct %v3 %fzero %fzero %slot
%packed_layer = OpCompositeExtract %float %guest_coord 2
%cube_slot = OpFDiv %float %packed_layer %eight
%cube = OpExtInst %float %math Floor %cube_slot
%layer = OpExtInst %float %math Fma %cube %minus_two %packed_layer
%coord = OpCompositeConstruct %v3 %fzero %fzero %layer
%tex = OpLoad %img %image
%s = OpLoad %samp %sampler
%sampled = OpSampledImage %pair %tex %s
%shape = OpImageQuerySizeLod %u3 %tex %zero
%layers = OpCompositeExtract %uint %shape 2
%lod = OpConvertUToF %float %layers
%pixel = OpImageSampleExplicitLod %v4 %sampled %coord Lod %lod
OpReturn
OpFunctionEnd
)";
    const auto code = Assemble(shader);
    const auto recipe = armgt::ProveMetalSampledCubeSelector(code, 0, 2);
    ARMGT_CHECK(recipe && recipe->location == 8 && recipe->component == 0);
    ARMGT_CHECK(recipe->max_selector == 255 && recipe->faces_per_selector == 6);
    ARMGT_CHECK(!armgt::ProveMetalSampledCubeSelector(code, 0, 3));

    constexpr std::array<std::pair<std::string_view, std::string_view>, 6> rejected{{
        {"OpDecorate %selector Flat\n", ""},
        {"%true %p0 %p0_plus_p20", "%true %p0 %other"},
        {"%float_selector %eight", "%float_selector %six"},
        {"%true %fzero %five", "%true %fzero %six"},
        {"%packed_layer %eight", "%packed_layer %six"},
        {"OpReturn", "%other_pixel = OpImageSampleImplicitLod %v4 %sampled %guest_coord\nOpReturn"},
    }};
    for (const auto& [before, after] : rejected) {
        auto variant = shader;
        variant.replace(variant.find(before), before.size(), after);
        ARMGT_CHECK(!armgt::ProveMetalSampledCubeSelector(Assemble(variant), 0, 2));
    }

    auto another_component = shader;
    const std::string_view selector_read{"%p0 = OpLoad %float %ptr\n"};
    another_component.replace(another_component.find(selector_read), selector_read.size(),
                              "%p0 = OpLoad %float %ptr_other\n");
    const auto specialized = Assemble(another_component);
    ARMGT_CHECK(code.size() == specialized.size());
    armgt::MetalSelectorProofs<armgt::MetalSampledCubeSelector> proofs;
    constexpr std::uint64_t guest_hash = 23;
    const auto first = proofs.Lookup(code, guest_hash, 0, 2, armgt::ProveMetalSampledCubeSelector);
    const auto component = proofs.Lookup(specialized, guest_hash, 0, 2, armgt::ProveMetalSampledCubeSelector);
    ARMGT_CHECK(first && first->component == 0);
    ARMGT_CHECK(component && component->location == 8 && component->component == 1);
}

void CheckFlatBranchSpecialization() {
    auto shader = std::string{kShader};
    shader.erase(shader.find("OpBranch %head"));
    shader += R"(
%active = OpINotEqual %bool %zero %limit
OpSelectionMerge %merge None
OpBranchConditional %active %copy %merge
%copy = OpLabel
%dest = OpAccessChain %puint %target %zero %zero
OpStore %dest %ignored
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
)";
    shader.erase(shader.find("OpDecorate %target NonWritable"),
                 std::string_view{"OpDecorate %target NonWritable"}.size());
    const auto original = Assemble(shader);
    for (auto enabled : {0u, 1u}) {
        auto code = original;
        const std::array words{enabled, 0xffffffffu};
        const auto guards = armgt::SpecializeMetalFlatBranches(code, 0, 7, words);
        ARMGT_CHECK(guards.size() == 1 && guards.front().offset == 0 && guards.front().value == enabled);
        bool store = false;
        bool destination_bound = false;
        for (std::size_t i = 5; i < code.size(); i += code[i] >> 16) {
            const auto op = code[i] & 0xffffu;
            store |= op == SpvOpStore;
            destination_bound |= op == SpvOpDecorate && code[i + 2] == SpvDecorationBinding &&
                                 code[i + 3] == 1;
        }
        ARMGT_CHECK(store == bool(enabled) && destination_bound == bool(enabled));
    }
    auto code = original;
    ARMGT_CHECK(armgt::SpecializeMetalFlatBranches(code, 0, 7, {}).empty() && code == original);
    // Scoped missing-binding filter: only fold branches whose dead arm touches a missing binding.
    {
        auto scoped = original;
        const std::array words{0u, 0xffffffffu};
        const std::array unrelated_missing{99u};
        ARMGT_CHECK(armgt::SpecializeMetalFlatBranches(scoped, 0, 7, words, unrelated_missing).empty() &&
                    scoped == original);
        const std::array target_missing{1u};
        const auto guards = armgt::SpecializeMetalFlatBranches(scoped, 0, 7, words, target_missing);
        ARMGT_CHECK(guards.size() == 1 && guards.front().offset == 0 && guards.front().value == 0u);
    }
    shader.erase(shader.find("OpDecorate %flat NonWritable"),
                 std::string_view{"OpDecorate %flat NonWritable"}.size());
    const auto writable = Assemble(shader);
    code = writable;
    ARMGT_CHECK(armgt::SpecializeMetalFlatBranches(code, 0, 7, std::array{0u}).empty() && code == writable);
}

void CheckVertexByteSelector() {
    constexpr std::string_view shader = R"(
OpCapability Shader
OpCapability Int8
OpCapability StorageBuffer8BitAccess
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %vertex %output %buffer %push
OpDecorate %vertex BuiltIn VertexIndex
OpDecorate %output Location 8
OpDecorate %buffer DescriptorSet 0
OpDecorate %buffer Binding 4
OpDecorate %buffer NonWritable
OpDecorate %array ArrayStride 1
OpDecorate %storage Block
OpMemberDecorate %storage 0 Offset 0
OpDecorate %params Block
OpMemberDecorate %params 0 Offset 0
%void = OpTypeVoid
%function = OpTypeFunction %void
%bool = OpTypeBool
%byte = OpTypeInt 8 0
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%uint4 = OpTypeVector %uint 4
%float4 = OpTypeVector %float 4
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%eight = OpConstant %uint 8
%stride = OpConstant %uint 48
%empty = OpConstantNull %byte
%black = OpConstantNull %float
%array = OpTypeRuntimeArray %byte
%storage = OpTypeStruct %array
%params = OpTypeStruct %uint
%input_uint = OpTypePointer Input %uint
%output_float4 = OpTypePointer Output %float4
%output_float = OpTypePointer Output %float
%storage_buffer = OpTypePointer StorageBuffer %storage
%storage_byte = OpTypePointer StorageBuffer %byte
%push_params = OpTypePointer PushConstant %params
%push_uint = OpTypePointer PushConstant %uint
%vertex = OpVariable %input_uint Input
%output = OpVariable %output_float4 Output
%buffer = OpVariable %storage_buffer StorageBuffer
%push = OpVariable %push_params PushConstant
%main = OpFunction %void None %function
%entry = OpLabel
%vid = OpLoad %uint %vertex
%index = OpIMul %uint %vid %stride
%mask_ptr = OpAccessChain %push_uint %push %zero
%mask = OpLoad %uint %mask_ptr
%bit = OpBitwiseAnd %uint %mask %one
%valid = OpINotEqual %bool %bit %zero
%length = OpArrayLength %uint %buffer 0
%bound = OpULessThan %bool %index %length
%available = OpLogicalAnd %bool %bound %valid
OpSelectionMerge %merge None
OpBranchConditional %available %sample %fallback
%sample = OpLabel
%address = OpAccessChain %storage_byte %buffer %zero %index
%loaded = OpLoad %byte %address
OpBranch %merge
%fallback = OpLabel
OpBranch %merge
%merge = OpLabel
%raw = OpPhi %byte %loaded %sample %empty %fallback
%wide = OpUConvert %uint %raw
%field = OpBitFieldUExtract %uint %wide %zero %eight
%fields = OpCompositeConstruct %uint4 %field %zero %zero %zero
%packed = OpBitcast %float4 %fields
%part = OpCompositeExtract %float %packed 0
%bits = OpBitcast %uint %part
%scaled = OpConvertUToF %float %bits
%scaled_fields = OpCompositeConstruct %float4 %scaled %black %black %black
%swizzled = OpVectorShuffle %float4 %scaled_fields %scaled_fields 4 0 0 1
%selected = OpCompositeExtract %float %swizzled 0
%integer = OpConvertFToU %uint %selected
%result = OpConvertUToF %float %integer
%destination = OpAccessChain %output_float %output %zero
OpStore %destination %result
OpReturn
OpFunctionEnd
)";
    const auto code = Assemble(shader);
    const auto selector = armgt::ProveMetalVertexByteSelector(code, 8, 0);
    ARMGT_CHECK(selector && selector->descriptor_set == 0 && selector->descriptor_binding == 4 &&
                selector->vertex_stride == 48);
    ARMGT_CHECK(!armgt::ProveMetalVertexByteSelector(code, 8, 1));
    std::string nonuniform{shader};
    const auto mask_check = nonuniform.find("%mask %one");
    ARMGT_CHECK(mask_check != std::string::npos);
    nonuniform.replace(mask_check, std::string_view{"%mask %one"}.size(), "%vid %one");
    ARMGT_CHECK(!armgt::ProveMetalVertexByteSelector(Assemble(nonuniform), 8, 0));
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 || argc == 4) {
        std::size_t count_dword = 178;
        if (argc == 4) {
            const std::string_view offset{argv[3]};
            const auto parsed = std::from_chars(offset.data(), offset.data() + offset.size(), count_dword);
            ARMGT_CHECK(parsed.ec == std::errc{} && parsed.ptr == offset.data() + offset.size());
        }
        auto flat = ReadWords(argv[2]);
        ARMGT_CHECK(flat.size() > count_dword);
        CheckBounds(ReadWords(argv[1]), flat, count_dword);
        return 0;
    }
    ARMGT_CHECK(argc == 1);
    CheckLoopReadExtent();
    CheckComputeReadExtent();
    CheckComputeCountWord();
    CheckFlatBranchSpecialization();
    CheckSampledLayerPrefix();
    CheckSampledCubeSelector();
    CheckVertexByteSelector();
    auto flat = std::array{4u, 0xdeadbeefu};
    const auto module = Assemble(kShader);
    const auto proof = armgt::ProveMetalShaderBufferExtent(module, 0, 1, 0, 7, flat);
    ARMGT_CHECK(proof && proof->flat_words.size() == 1);
    CheckBounds(module, flat, 0);
    flat[0] = 16384;
    ARMGT_CHECK(!armgt::ProveMetalShaderBufferExtent(module, 0, 1, 0, 7, flat));
    flat[0] = 4;
    CheckBounds(GuardedShader(), flat, 0);

    auto size_query = std::string{kShader};
    size_query.insert(size_query.find("%limit_ptr ="), "%size = OpArrayLength %uint %target 0\n");
    size_query.insert(size_query.find("%limit ="), "%escaped_size = OpIAdd %uint %size %one\n");
    flat[0] = 4;
    ARMGT_CHECK(!armgt::ProveMetalShaderBufferExtent(Assemble(size_query), 0, 1, 0, 7, flat));
}
