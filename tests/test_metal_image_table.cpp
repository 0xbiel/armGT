#include "armgt/metal_image_table.hpp"
#include "metal_spirv_module.h"
#include "test_check.hpp"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <fstream>
#include <string>
#include <vector>

namespace {
using namespace armgt::spirv;

// One domain sample controlled by valid_images.x bit 2. Keep the broadcast
// result numbered so the test supplies the same SSA id as the IR bridge.
constexpr auto kProgram = R"(
OpCapability Shader
OpCapability Tessellation
OpCapability GroupNonUniformBallot
OpMemoryModel Logical GLSL450
OpEntryPoint TessellationEvaluation %main "main" %image %sampler %aux %color %position %hull %coord %patch
OpExecutionMode %main Triangles
OpExecutionMode %main SpacingFractionalOdd
OpExecutionMode %main VertexOrderCw
OpDecorate %image DescriptorSet 0
OpDecorate %image Binding 7
OpDecorate %sampler DescriptorSet 0
OpDecorate %sampler Binding 8
OpDecorate %push Block
OpMemberDecorate %push 0 Offset 0
OpMemberDecorate %push 1 Offset 4
OpMemberDecorate %push 2 Offset 8
OpMemberDecorate %push 3 Offset 12
OpMemberDecorate %push 4 Offset 16
OpMemberDecorate %push 5 Offset 32
OpMemberDecorate %push 6 Offset 48
OpMemberDecorate %push 7 Offset 56
OpMemberDecorate %push 8 Offset 64
OpDecorate %color Location 0
OpDecorate %position BuiltIn Position
OpDecorate %hull Location 0
OpDecorate %coord BuiltIn TessCoord
OpDecorate %patch Patch
OpDecorate %patch Location 3
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%u = OpTypeInt 32 0
%f = OpTypeFloat 32
%u2 = OpTypeVector %u 2
%u4 = OpTypeVector %u 4
%f2 = OpTypeVector %f 2
%f3 = OpTypeVector %f 3
%f4 = OpTypeVector %f 4
%push = OpTypeStruct %f %f %f %f %u4 %u4 %u2 %u2 %u2
%pp = OpTypePointer PushConstant %push
%pu = OpTypePointer PushConstant %u
%po = OpTypePointer Output %f4
%img = OpTypeImage %f 2D 0 0 0 1 Unknown
%pi = OpTypePointer UniformConstant %img
%smp = OpTypeSampler
%ps = OpTypePointer UniformConstant %smp
%si = OpTypeSampledImage %img
%zero = OpConstant %u 0
%one = OpConstant %u 1
%two = OpConstant %u 2
%points = OpConstant %u 32
%control = OpTypeArray %f4 %two
%controls = OpTypeArray %control %points
%pc = OpTypePointer Input %controls
%pf3 = OpTypePointer Input %f3
%pf4 = OpTypePointer Input %f4
%sub = OpConstant %u 3
%four = OpConstant %u 4
%eight = OpConstant %u 8
%z = OpConstant %f 0
%uv = OpConstantComposite %f2 %z %z
%fallback = OpConstantComposite %f4 %z %z %z %z
%aux = OpVariable %pp PushConstant
%image = OpVariable %pi UniformConstant
%sampler = OpVariable %ps UniformConstant
%color = OpVariable %po Output
%position = OpVariable %po Output
%hull = OpVariable %pc Input
%coord = OpVariable %pf3 Input
%patch = OpVariable %pf4 Input
%main = OpFunction %void None %fn
%start = OpLabel
%uvw = OpLoad %f3 %coord
%x = OpCompositeExtract %f %uvw 0
%y = OpCompositeExtract %f %uvw 1
%w = OpCompositeExtract %f %uvw 2
%pa = OpAccessChain %pf4 %hull %zero %zero
%pb = OpAccessChain %pf4 %hull %one %zero
%pd = OpAccessChain %pf4 %hull %two %zero
%a = OpLoad %f4 %pa
%b = OpLoad %f4 %pb
%d = OpLoad %f4 %pd
%ax = OpVectorTimesScalar %f4 %a %x
%by = OpVectorTimesScalar %f4 %b %y
%dw = OpVectorTimesScalar %f4 %d %w
%ab = OpFAdd %f4 %ax %by
%pos = OpFAdd %f4 %ab %dw
OpStore %position %pos
%base_ptr = OpAccessChain %pf4 %hull %zero %one
%base = OpLoad %f4 %base_ptr
%delta = OpLoad %f4 %patch
%tint = OpFAdd %f4 %base %delta
%ptr = OpAccessChain %pu %aux %eight %zero
%word = OpLoad %u %ptr
%123 = OpGroupNonUniformBroadcast %u %sub %word %zero
%masked = OpBitwiseAnd %u %word %four
%ok = OpINotEqual %bool %masked %zero
OpSelectionMerge %end None
OpBranchConditional %ok %active %missing
%active = OpLabel
%tex = OpLoad %img %image
%s = OpLoad %smp %sampler
%pair = OpSampledImage %si %tex %s
%value = OpImageSampleExplicitLod %f4 %pair %uv Lod %z
OpBranch %end
%missing = OpLabel
OpBranch %end
%end = OpLabel
%result = OpPhi %f4 %value %active %fallback %missing
%pixel = OpFMul %f4 %tint %result
OpStore %color %pixel
OpReturn
OpFunctionEnd
)";

std::vector<Id> Assemble(const std::string& code) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::vector<Id> words;
    ARMGT_CHECK(tools.Assemble(code, &words, SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS));
    ARMGT_CHECK(tools.Validate(words));
    return words;
}
} // namespace

int main(int argc, char** argv) {
    using armgt::ExpandMetalImageTable;
    const auto code = Assemble(kProgram);
    if (argc == 3 && std::string{argv[1]} == "--write-domain") {
        const auto expanded = ExpandMetalImageTable(code, 7, 2, 123, 32);
        ARMGT_CHECK(expanded);
        std::ofstream out(argv[2], std::ios::binary);
        out.write(reinterpret_cast<const char*>(expanded->spirv.data()),
                  expanded->spirv.size() * sizeof(Id));
        out.close();
        ARMGT_CHECK(out.good());
        return 0;
    }
    for (const Id n : {1u, 3u, 31u, 32u}) {
        const auto expanded = ExpandMetalImageTable(code, 7, 2, 123, n);
        ARMGT_CHECK(expanded && expanded->bindings.size() == n && expanded->bindings.front() == 7);
        const auto& words = expanded->spirv;
        Module m{words, {}, std::vector<const Instruction*>(words[3])};
        ARMGT_CHECK(m.Parse());
        for (Id row = 0; row < n; ++row) {
            const auto binding = expanded->bindings[row];
            ARMGT_CHECK(binding == (row ? 8 + row : 7));
            ARMGT_CHECK(DescriptorVariable(m, 0, binding) != 0);
        }
        const auto count = [&](SpvOp op) {
            return std::ranges::count(m.instructions, op, &Instruction::Op);
        };
        ARMGT_CHECK(count(SpvOpGroupNonUniformBroadcast) == 1);
        ARMGT_CHECK(count(SpvOpImageSampleExplicitLod) == n);
        ARMGT_CHECK(count(SpvOpSwitch) == 1);
        const auto it = std::ranges::find(m.instructions, SpvOpSwitch, &Instruction::Op);
        ARMGT_CHECK(it->words.size() == 3 + n * 2);
        const auto* select = m.Definition(it->words[1], SpvOpSelect);
        ARMGT_CHECK(select && select->words[4] == 123);
        ARMGT_CHECK(m.Definition(select->words[5], SpvOpConstant)->words[3] == 32);
        for (Id row = 0; row < n; ++row) ARMGT_CHECK(it->words[3 + row * 2] == row);
    }
    ARMGT_CHECK(!ExpandMetalImageTable(code, 8, 2, 123, 2));
    ARMGT_CHECK(!ExpandMetalImageTable(code, 7, 3, 123, 2));
    ARMGT_CHECK(!ExpandMetalImageTable(code, 7, 2, 0, 2));
    ARMGT_CHECK(!ExpandMetalImageTable(code, 7, 2, 123, 0));
    ARMGT_CHECK(!ExpandMetalImageTable(code, 7, 2, 123, 33));
    std::string unrelated{kProgram};
    unrelated.replace(unrelated.find("%word %four"), 11, "%word %one");
    ARMGT_CHECK(!ExpandMetalImageTable(Assemble(unrelated), 7, 2, 123, 2));
    std::string wrong_offset{kProgram};
    wrong_offset.replace(wrong_offset.find("Offset 64"), 9, "Offset 80");
    ARMGT_CHECK(!ExpandMetalImageTable(Assemble(wrong_offset), 7, 2, 123, 2));
    std::string duplicate{kProgram};
    duplicate.insert(duplicate.find("%tex ="), "%extra = OpLoad %img %image\n");
    ARMGT_CHECK(!ExpandMetalImageTable(Assemble(duplicate), 7, 2, 123, 2));
}
