#include "metal_compute_image_lod.h"
#include "test_check.hpp"
#include "armgt/guest_memory_map.hpp"

#include <spirv-tools/libspirv.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <unistd.h>

namespace {

std::vector<std::uint32_t> Assemble(std::string_view text) {
    using Context = std::unique_ptr<spv_context_t, decltype(&spvContextDestroy)>;
    const Context context(spvContextCreate(SPV_ENV_VULKAN_1_2), spvContextDestroy);
    ARMGT_CHECK(context);
    spv_binary binary = nullptr;
    spv_diagnostic diag = nullptr;
    const auto status = spvTextToBinary(context.get(), text.data(), text.size(), &binary, &diag);
    if (status != SPV_SUCCESS) {
        if (diag && diag->error) {
            std::fprintf(stderr, "SPIR-V assembly failed: %s\n", diag->error);
        }
        spvDiagnosticDestroy(diag);
        ARMGT_CHECK(false);
    }
    spvDiagnosticDestroy(diag);
    std::vector<std::uint32_t> words(binary->code, binary->code + binary->wordCount);
    spvBinaryDestroy(binary);
    return words;
}

std::vector<std::uint32_t> ReadWords(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto bytes = input.tellg();
    ARMGT_CHECK(bytes > 0 && bytes % sizeof(std::uint32_t) == 0);
    std::vector<std::uint32_t> words(static_cast<std::size_t>(bytes) / sizeof(std::uint32_t));
    input.seekg(0);
    ARMGT_CHECK(input.read(reinterpret_cast<char*>(words.data()), bytes));
    return words;
}

armgt::MetalVerifiedShaderStage MakeStage(std::vector<std::uint32_t> spirv,
                                          bool with_flat = true,
                                          std::uint32_t flat_set = 0,
                                          std::uint32_t flat_binding = 0) {
    armgt::MetalVerifiedShaderStage stage{};
    stage.program.spirv = std::move(spirv);
    if (with_flat) {
        armgt::MetalVerifiedShaderSrt srt{};
        srt.flat_buffer = armgt::MetalVerifiedShaderSrt::Binding{flat_set, flat_binding, 0};
        srt.dword_count = 46;
        stage.srt = std::move(srt);
    }
    return stage;
}

void ReplaceOnce(std::string& text, std::string_view before, std::string_view after) {
    const auto pos = text.find(before);
    ARMGT_CHECK(pos != std::string::npos);
    text.replace(pos, before.size(), after);
}

// Capture-shaped shader modeled directly on shaders-run66/95ec2759.spvasm:
// - flat buffer (set 0, binding 0, NonWritable)
// - cs_img0 (set 0, binding 1, sampled 2D): OpImageFetch Lod (flat[42] - 1) under flat[42] != 0
// - cs_img1 (set 0, binding 2, sampled 2D): OpImageFetch None (level 0) under flat[42] == 0
// - cs_img2 (set 0, binding 3, storage 2D): OpImageWrite Lod flat[42]
constexpr std::string_view kCaptureShapedShader = R"(
OpCapability Shader
OpCapability ImageReadWriteLodAMD
OpExtension "SPV_AMD_shader_image_load_store_lod"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %flat %img0 %img1 %img2
OpExecutionMode %main LocalSize 8 8 1
OpDecorate %arr ArrayStride 4
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %flat DescriptorSet 0
OpDecorate %flat Binding 0
OpDecorate %flat NonWritable
OpDecorate %img0 DescriptorSet 0
OpDecorate %img0 Binding 1
OpDecorate %img1 DescriptorSet 0
OpDecorate %img1 Binding 2
OpDecorate %img2 DescriptorSet 0
OpDecorate %img2 Binding 3
%void = OpTypeVoid
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%f32 = OpTypeFloat 32
%u32v2 = OpTypeVector %u32 2
%f32v4 = OpTypeVector %f32 4
%arr = OpTypeRuntimeArray %u32
%block = OpTypeStruct %arr
%pblock = OpTypePointer StorageBuffer %block
%pu32 = OpTypePointer StorageBuffer %u32
%img_sampled = OpTypeImage %f32 2D 0 0 0 1 Unknown
%pimg_sampled = OpTypePointer UniformConstant %img_sampled
%img_storage = OpTypeImage %f32 2D 0 0 0 2 Unknown
%pimg_storage = OpTypePointer UniformConstant %img_storage
%fn = OpTypeFunction %void
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%c42 = OpConstant %u32 42
%cm1 = OpConstant %u32 4294967295
%coord = OpConstantNull %u32v2
%zero4 = OpConstantNull %f32v4
%flat = OpVariable %pblock StorageBuffer
%img0 = OpVariable %pimg_sampled UniformConstant
%img1 = OpVariable %pimg_sampled UniformConstant
%img2 = OpVariable %pimg_storage UniformConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%ptr42 = OpAccessChain %pu32 %flat %c0 %c42
%mip = OpLoad %u32 %ptr42
%nz = OpINotEqual %bool %c0 %mip
%is0 = OpLogicalNot %bool %nz
OpSelectionMerge %after_src None
OpBranchConditional %nz %read_src %after_src
%read_src = OpLabel
%src_lod = OpIAdd %u32 %mip %cm1
%t0 = OpLoad %img_sampled %img0
%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod
OpBranch %after_src
%after_src = OpLabel
%p0 = OpPhi %f32v4 %v0 %read_src %zero4 %entry
OpSelectionMerge %after_base None
OpBranchConditional %is0 %read_base %after_base
%read_base = OpLabel
%t1 = OpLoad %img_sampled %img1
%v1 = OpImageFetch %f32v4 %t1 %coord None
OpBranch %after_base
%after_base = OpLabel
%out = OpPhi %f32v4 %v1 %read_base %p0 %after_src
%t2 = OpLoad %img_storage %img2
OpImageWrite %t2 %coord %out Lod %mip
OpReturn
OpFunctionEnd
)";

struct ImageDispatchFixture {
    static constexpr std::uint64_t base = 0x7200100000;
    static constexpr std::uint64_t source_mirror = base + 0x10000;
    armgt::GuestMemoryMap memory;
    std::array<std::uint32_t, 46> flat{};
    armgt::DirectMetalBackend backend;

    explicit ImageDispatchFixture(armgt::MetalVerifiedShaderStage stage, bool mirror_source = false) {
        using namespace armgt;
        char path[] = "/tmp/armgt-compute-image-XXXXXX";
        const int fd = mkstemp(path);
        ARMGT_CHECK(fd >= 0 && ftruncate(fd, 0x10000) == 0);
        ARMGT_CHECK(memory.MapRegion(0, base, 0x10000, 0, 3, path, false) == Status::Ok);
        if (mirror_source) {
            ARMGT_CHECK(memory.MapRegion(1, source_mirror, 0x4000, 0x4000, 3, path, false) == Status::Ok);
        }
        ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
        // A one-instruction guest program identifies the test compiler's permutation.
        constexpr std::array<std::uint32_t, 8> shader{
            0xbf810000, 0x5362724f, 0x01726468, 4u << 8, 0, 0, 0, 0};
        ARMGT_CHECK(memory.WriteDirect(base, shader.data(), sizeof(shader)));
        stage.program.gcn = {shader[0]};
        stage.srt->refresh = [this](const auto&, auto, auto words, auto&) {
            std::ranges::copy(flat, words.begin());
            return true;
        };
        MetalBackendConfig config{.create_window = false};
        config.compile_compute_program = [stage = std::move(stage)](
            const GuestMemoryMap&, const MetalGuestComputeDispatch& dispatch, std::string&, const MetalShaderInputReader&) {
            return MetalVerifiedComputeProgram{.stage = stage, .workgroup_size = dispatch.workgroup_size,
                .pgm_rsrc1 = dispatch.pgm_rsrc1, .pgm_rsrc2 = dispatch.pgm_rsrc2};
        };
        ARMGT_CHECK(backend.Initialize(config, &memory));
        backend.MapComputeQueue(0, 0, base + 0x1000, base + 0x2000, 128);
    }

    void Dispatch(unsigned z = 1) {
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(base >> 8), 0u,
            0xc0027602u, 0x212u, 0u, 0u, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0031502u, 1u, 1u, z, 1u};
        backend.SubmitAsc(1, commands.data(), commands.size());
    }
};

void CheckGuardedImageDispatch() {
    using namespace armgt;
    constexpr auto source = ImageDispatchFixture::base + 0x4000;
    constexpr auto destination = source + 0x4000, unavailable = destination + 0x4000;
    std::string assembly{kCaptureShapedShader};
    ReplaceOnce(assembly, "LocalSize 8 8 1", "LocalSize 1 1 1");
    auto stage = MakeStage(Assemble(assembly));
    constexpr auto format = MetalGuestTextureFormat::R32Float;
    constexpr auto type = MetalGuestTextureType::Texture2D;
    stage.images = {{0, 1, 16, format, type, 0}, {0, 2, 24, format, type, 1},
                    {0, 3, 32, format, type, 2, false, true}};
    ImageDispatchFixture fixture{std::move(stage)};
    fixture.memory.MarkGpuWritten(unavailable, 256);
    const auto descriptor = [&](unsigned offset, std::uint64_t address, unsigned last_level) {
        const std::array words{std::uint32_t(address >> 8), (4u << 20) | (7u << 26), 3u | (3u << 14),
                               (9u << 28) | (8u << 20) | (last_level << 16) | 0xfacu, 0u, 0u, 0u, 0u};
        std::ranges::copy(words, fixture.flat.begin() + offset);
        return DecodeMetalGuestTexture(words, format, type);
    };
    const auto output = descriptor(32, destination, 2);
    const auto sampled = descriptor(16, source, 1);
    ARMGT_CHECK(output && output->mips.size() == 3 && sampled && sampled->mips.size() == 2);
    unsigned completed = 0;
    for (unsigned level : {0, 1, 2, 0}) {
        ARMGT_CHECK(descriptor(16, level ? source : unavailable, 1));
        ARMGT_CHECK(descriptor(24, level ? unavailable : source, 1));
        fixture.flat[42] = level;
        const unsigned fetched = level ? level - 1 : 0;
        const auto sibling = source + sampled->mips[1 - fetched].guest_offset;
        const float sample = 10.0f + completed;
        ARMGT_CHECK(fixture.memory.WriteDirect(source + sampled->mips[fetched].guest_offset, &sample, sizeof(sample)));
        fixture.memory.MarkGpuWritten(sibling, sizeof(float));
        fixture.Dispatch();
        ++completed;
        ARMGT_CHECK(fixture.backend.GetTelemetry().ace_batches_submitted == completed);
        float actual = 0;
        ARMGT_CHECK(fixture.memory.ReadNonFaulting(destination + output->mips[level].guest_offset, &actual, sizeof(actual)));
        ARMGT_CHECK(fixture.memory.IsSubresourceGpuWritten(sibling, sizeof(float)));
        ARMGT_CHECK(actual == sample && fixture.memory.IsSubresourceGpuWritten(unavailable, 256));
        fixture.memory.ClearSubresourceGpuWritten(sibling, sizeof(float));
    }
    // The same pipeline must fail if the shader selects the unavailable producer.
    fixture.flat[42] = 1;
    fixture.Dispatch();
    ARMGT_CHECK(fixture.backend.GetTelemetry().compute_dispatches_encoded == completed);
}

void Verify95ec2759Proof(const armgt::MetalVerifiedShaderStage& stage,
                         std::span<const std::uint32_t> captured_flat) {
    const auto lods = armgt::ResolveComputeImageLods(stage);
    ARMGT_CHECK(lods.has_value());
    ARMGT_CHECK(lods->size() == 3);

    const auto find_entry = [&](std::uint32_t binding) -> const armgt::MetalComputeImageLod* {
        for (const auto& entry : *lods) {
            if (entry.descriptor_set == 0 && entry.descriptor_binding == binding) return &entry;
        }
        return nullptr;
    };

    const auto* src = find_entry(1);
    const auto* base = find_entry(2);
    const auto* dst = find_entry(3);
    ARMGT_CHECK(src && base && dst);

    const std::vector<armgt::MetalComputeFlatCondition> expect_nz{{42, 0, true}};
    const std::vector<armgt::MetalComputeFlatCondition> expect_eq0{{42, 0, false}};
    ARMGT_CHECK(src->sampled && !src->write && src->from_flat_buffer &&
                src->level_or_dword == 42 && src->level_offset == -1 && !src->layer &&
                src->conditions == expect_nz);

    ARMGT_CHECK(base->sampled && !base->write && !base->from_flat_buffer &&
                base->level_or_dword == 0 && base->level_offset == 0 && !base->layer &&
                base->conditions == expect_eq0);

    ARMGT_CHECK(!dst->sampled && dst->write && dst->from_flat_buffer &&
                dst->level_or_dword == 42 && dst->level_offset == 0 && !dst->layer &&
                dst->conditions.empty());

    // Evaluate against captured flat buffer (where flat[42] == 0).
    ARMGT_CHECK(captured_flat.size() > 42 && captured_flat[42] == 0);
    {
        const auto m0 = armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, captured_flat);
        const auto m1 = armgt::ResolveComputeImageMipMasks(*lods, 0, 2, true, false, 6, captured_flat);
        const auto m2 = armgt::ResolveComputeImageMipMasks(*lods, 0, 3, false, true, 6, captured_flat);
        ARMGT_CHECK(m0 && m0->initialize == 0u && m0->writeback == 0u);
        ARMGT_CHECK(m1 && m1->initialize == (1u << 0) && m1->writeback == 0u);
        ARMGT_CHECK(m2 && m2->initialize == (1u << 0) && m2->writeback == (1u << 0));
    }

    // Evaluate across mip levels 1..5.
    std::vector<std::uint32_t> flat(captured_flat.begin(), captured_flat.end());
    for (std::uint32_t mip = 1; mip < 6; ++mip) {
        flat[42] = mip;
        const auto m0 = armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat);
        const auto m1 = armgt::ResolveComputeImageMipMasks(*lods, 0, 2, true, false, 6, flat);
        const auto m2 = armgt::ResolveComputeImageMipMasks(*lods, 0, 3, false, true, 6, flat);
        ARMGT_CHECK(m0 && m0->initialize == (1u << (mip - 1)) && m0->writeback == 0u);
        ARMGT_CHECK(m1 && m1->initialize == 0u && m1->writeback == 0u);
        ARMGT_CHECK(m2 && m2->initialize == (1u << mip) && m2->writeback == (1u << mip));
    }

    // Out-of-range mip levels fall back conservatively (std::nullopt).
    flat[42] = 6;
    const auto m0_edge = armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat);
    ARMGT_CHECK(m0_edge && m0_edge->initialize == (1u << 5) && m0_edge->writeback == 0u);
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 3, false, true, 6, flat));

    flat[42] = 7;
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat));
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 3, false, true, 6, flat));

    // Empty flat buffer: constant level 0 stays bounded; flat-dependent bindings fall back.
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, {}));
    const auto m1_empty = armgt::ResolveComputeImageMipMasks(*lods, 0, 2, true, false, 6, {});
    ARMGT_CHECK(m1_empty && m1_empty->initialize == (1u << 0) && m1_empty->writeback == 0u);
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 3, false, true, 6, {}));

    // Kind mismatches and unknown bindings fall back.
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 1, false, false, 6, captured_flat));
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, true, 6, captured_flat));
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 3, true, false, 6, captured_flat));
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 9, true, false, 6, captured_flat));

    // Without SRT flat buffer metadata, flat-dependent bindings are omitted while level-0 survives.
    auto no_srt = stage;
    no_srt.srt.reset();
    const auto no_srt_lods = armgt::ResolveComputeImageLods(no_srt);
    ARMGT_CHECK(no_srt_lods && no_srt_lods->size() == 1);
    ARMGT_CHECK(no_srt_lods->front().descriptor_binding == 2 &&
                no_srt_lods->front().sampled &&
                !no_srt_lods->front().from_flat_buffer &&
                no_srt_lods->front().level_or_dword == 0 &&
                no_srt_lods->front().conditions.empty());
}

void CheckCaptureShapedValidVariants() {
    std::vector<std::uint32_t> flat(46, 0u);
    Verify95ec2759Proof(MakeStage(Assemble(kCaptureShapedShader)), flat);

    // Commutative OpIAdd(cm1, mip) and OpISub(mip, 1) both yield flat[42] - 1.
    for (const std::string_view expr : {"%src_lod = OpIAdd %u32 %cm1 %mip", "%src_lod = OpISub %u32 %mip %c1"}) {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%src_lod = OpIAdd %u32 %mip %cm1", expr);
        Verify95ec2759Proof(MakeStage(Assemble(text)), flat);
    }

    // Positive offset flat[42] + 1 must guard against uint32 wraparound at 0xffffffff.
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%src_lod = OpIAdd %u32 %mip %cm1", "%src_lod = OpIAdd %u32 %mip %c1");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(lods.has_value());
        flat[42] = 2;
        const auto ok = armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat);
        ARMGT_CHECK(ok && ok->initialize == (1u << 3));
        flat[42] = 0xffffffffu;
        ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat));
    }

    // Unguarded flat[42] - 1 succeeds for flat[42] >= 1 and falls back on underflow at flat[42] == 0.
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "OpSelectionMerge %after_src None\nOpBranchConditional %nz %read_src %after_src",
                    "OpBranch %read_src");
        ReplaceOnce(text, "%p0 = OpPhi %f32v4 %v0 %read_src %zero4 %entry", "%p0 = OpCopyObject %f32v4 %v0");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(lods.has_value());
        flat[42] = 0;
        ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat));
        flat[42] = 3;
        const auto ok = armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat);
        ARMGT_CHECK(ok && ok->initialize == (1u << 2));
    }

    // OpImageFetch without ImageOperands (5 words) and with explicit constant Lod 2 union together.
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text,
                    "%v1 = OpImageFetch %f32v4 %t1 %coord None",
                    "%v1a = OpImageFetch %f32v4 %t1 %coord\n"
                    "%v1 = OpImageFetch %f32v4 %t1 %coord Lod %c2");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(lods.has_value());
        flat[42] = 0;
        const auto mask = armgt::ResolveComputeImageMipMasks(*lods, 0, 2, true, false, 6, flat);
        ARMGT_CHECK(mask && mask->initialize == ((1u << 0) | (1u << 2)) && mask->writeback == 0u);
    }

    // Read-only dynamic load from the flat buffer does not break immutability.
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%nz = OpINotEqual %bool %c0 %mip",
                    "%dyn_ptr = OpAccessChain %pu32 %flat %c0 %mip\n"
                    "%dyn_val = OpLoad %u32 %dyn_ptr\n"
                    "%nz = OpINotEqual %bool %c0 %mip");
        flat[42] = 0;
        Verify95ec2759Proof(MakeStage(Assemble(text)), flat);
    }
}

void CheckSpecializedGraphicsMipUsage() {
    auto first = std::string{kCaptureShapedShader};
    ReplaceOnce(first, "%t0 %coord Lod %src_lod", "%t0 %coord Lod %c1");
    auto second = first;
    ReplaceOnce(second, "%t0 %coord Lod %c1", "%t0 %coord Lod %c2");
    auto level_one = MakeStage(Assemble(first));
    auto level_two = MakeStage(Assemble(second));
    level_one.program.orb_hash = level_two.program.orb_hash = 42;
    ARMGT_CHECK(level_one.program.spirv.size() == level_two.program.spirv.size());
    const auto mip_mask = [](const armgt::MetalVerifiedShaderStage& stage) {
        const auto* usage = armgt::GraphicsImageSampleUsage(stage);
        ARMGT_CHECK(usage);
        const auto it = std::ranges::find(*usage, 1u, &armgt::MetalGraphicsImageSampleUsage::descriptor_binding);
        ARMGT_CHECK(it != usage->end() && !it->unknown_lod);
        return it->fixed_mip_mask;
    };
    ARMGT_CHECK(mip_mask(level_one) == (1u << 1));
    ARMGT_CHECK(mip_mask(level_two) == (1u << 2));
    ARMGT_CHECK(mip_mask(level_one) == (1u << 1));
}

void CheckConservativeRejections() {
    std::vector<std::uint32_t> flat(46, 0u);
    flat[42] = 2;

    const auto has_binding = [](const std::optional<std::vector<armgt::MetalComputeImageLod>>& lods,
                                std::uint32_t binding, bool sampled) {
        if (!lods) return false;
        return std::ranges::any_of(*lods, [&](const auto& e) {
            return e.descriptor_set == 0 && e.descriptor_binding == binding && e.sampled == sampled;
        });
    };

    // 1. Unsupported sampled image operations on img0 reject img0 while keeping img1 and storage img2.
    {
        // OpSampledImage + OpImageSampleExplicitLod with Grad (not Lod) rejects img0.
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "OpDecorate %img2 Binding 3",
                    "OpDecorate %img2 Binding 3\nOpDecorate %samp DescriptorSet 0\nOpDecorate %samp Binding 4");
        ReplaceOnce(text, "%fn = OpTypeFunction %void",
                    "%tsamp = OpTypeSampler\n%psamp = OpTypePointer UniformConstant %tsamp\n"
                    "%tsampled = OpTypeSampledImage %img_sampled\n%f32v2 = OpTypeVector %f32 2\n"
                    "%fn = OpTypeFunction %void");
        ReplaceOnce(text, "%zero4 = OpConstantNull %f32v4",
                    "%zero4 = OpConstantNull %f32v4\n%uv = OpConstantNull %f32v2");
        ReplaceOnce(text, "%img2 = OpVariable %pimg_storage UniformConstant",
                    "%img2 = OpVariable %pimg_storage UniformConstant\n%samp = OpVariable %psamp UniformConstant");
        ReplaceOnce(text, "OpEntryPoint GLCompute %main \"main\" %flat %img0 %img1 %img2",
                    "OpEntryPoint GLCompute %main \"main\" %flat %img0 %img1 %img2 %samp");
        ReplaceOnce(text, "%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod",
                    "%sval = OpLoad %tsamp %samp\n%comb = OpSampledImage %tsampled %t0 %sval\n"
                    "%v0 = OpImageSampleExplicitLod %f32v4 %comb %uv Grad %uv %uv");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }
    {
        // OpImageQuerySizeLod with non-zero LOD on img0 rejects img0.
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "OpCapability Shader", "OpCapability Shader\nOpCapability ImageQuery");
        ReplaceOnce(text, "%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod",
                    "%sz = OpImageQuerySizeLod %u32v2 %t0 %c1\n%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }
    {
        // OpImageQueryLevels on img0 rejects img0 while keeping img1 and storage img2.
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "OpCapability Shader", "OpCapability Shader\nOpCapability ImageQuery");
        ReplaceOnce(text, "%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod",
                    "%lvls = OpImageQueryLevels %u32 %t0\n%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }
    {
        // Extra ImageOperands (Lod | ConstOffset) on img0 rejects img0.
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod",
                    "%v0 = OpImageFetch %f32v4 %t0 %coord Lod|ConstOffset %src_lod %coord");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }

    // 2. Image value escapes (OpCopyObject, OpFunctionCall) reject img0 conservatively.
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod",
                    "%t0_copy = OpCopyObject %img_sampled %t0\n%v0 = OpImageFetch %f32v4 %t0_copy %coord Lod %src_lod");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%fn = OpTypeFunction %void",
                    "%fn = OpTypeFunction %void\n%helper_ty = OpTypeFunction %f32v4 %img_sampled");
        ReplaceOnce(text, "%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod",
                    "%v0 = OpFunctionCall %f32v4 %helper %t0");
        text += R"(
%helper = OpFunction %f32v4 None %helper_ty
%arg_img = OpFunctionParameter %img_sampled
%h_entry = OpLabel
%h_val = OpImageFetch %f32v4 %arg_img %coord None
OpReturnValue %h_val
OpFunctionEnd
)";
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }

    // 3. An unproven array coordinate, 3D, MS and depth fetches retain the full binding.
    for (const auto& [img_decl, coord_decl] : std::array<std::pair<std::string_view, std::string_view>, 4>{{
             {"%img_sampled = OpTypeImage %f32 2D 0 1 0 1 Unknown", "%u32v2 = OpTypeVector %u32 3"},
             {"%img_sampled = OpTypeImage %f32 3D 0 0 0 1 Unknown", "%u32v2 = OpTypeVector %u32 3"},
             {"%img_sampled = OpTypeImage %f32 2D 0 0 1 1 Unknown", "%u32v2 = OpTypeVector %u32 2"},
             {"%img_sampled = OpTypeImage %f32 2D 1 0 0 1 Unknown", "%u32v2 = OpTypeVector %u32 2"},
         }}) {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%img_sampled = OpTypeImage %f32 2D 0 0 0 1 Unknown", img_decl);
        if (coord_decl != "%u32v2 = OpTypeVector %u32 2") {
            ReplaceOnce(text, "%img_storage = OpTypeImage %f32 2D 0 0 0 2 Unknown",
                        "%img_storage = OpTypeImage %f32 2D 0 1 0 2 Unknown");
            ReplaceOnce(text, "%u32v2 = OpTypeVector %u32 2", coord_decl);
        }
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(!has_binding(lods, 2, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }

    // 4. Unknown LOD expressions (non-commutative OpISub, OpIMul, mixed valid + unknown) reject img0.
    for (const std::string_view bad_lod : {
             "%src_lod = OpISub %u32 %c1 %mip",
             "%src_lod = OpIMul %u32 %mip %c2",
         }) {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%src_lod = OpIAdd %u32 %mip %cm1", bad_lod);
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }
    {
        // One valid fetch + one unknown-LOD fetch on img0 rejects ALL of img0.
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%v0 = OpImageFetch %f32v4 %t0 %coord Lod %src_lod",
                    "%bad_lod = OpIMul %u32 %mip %c2\n"
                    "%v0a = OpImageFetch %f32v4 %t0 %coord Lod %src_lod\n"
                    "%v0 = OpImageFetch %f32v4 %t0 %coord Lod %bad_lod");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }

    // 5. Flat buffer immutability violations reject flat-dependent LODs while preserving level-0 img1.
    {
        // Missing NonWritable decoration.
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "OpDecorate %flat NonWritable\n", "");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
        ARMGT_CHECK(!has_binding(lods, 3, false));
        // Without immutable flat buffer, img1 has no flat guard so it always reads level 0.
        const auto m1 = armgt::ResolveComputeImageMipMasks(*lods, 0, 2, true, false, 6, flat);
        ARMGT_CHECK(m1 && m1->initialize == (1u << 0));
    }
    {
        // OpStore to flat buffer (even if decorated NonWritable).
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%nz = OpINotEqual %bool %c0 %mip",
                    "OpStore %ptr42 %c0\n%nz = OpINotEqual %bool %c0 %mip");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(!has_binding(lods, 3, false));
    }
    {
        // Pointer escape via OpCopyObject on flat access chain.
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%mip = OpLoad %u32 %ptr42",
                    "%ptr_alias = OpCopyObject %pu32 %ptr42\n%mip = OpLoad %u32 %ptr_alias");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(!has_binding(lods, 3, false));
    }
    {
        // Stage metadata marks the flat binding writable.
        auto stage = MakeStage(Assemble(kCaptureShapedShader));
        armgt::MetalVerifiedShaderBuffer buf{};
        buf.descriptor_set = 0;
        buf.descriptor_binding = 0;
        buf.writable = true;
        stage.buffers.push_back(buf);
        const auto lods = armgt::ResolveComputeImageLods(stage);
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(!has_binding(lods, 3, false));
    }

    // 6. Duplicate (set, binding) aliasing rejects the aliased binding.
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "OpEntryPoint GLCompute %main \"main\" %flat %img0 %img1 %img2",
                    "OpEntryPoint GLCompute %main \"main\" %flat %img0 %img0_alias %img1 %img2");
        ReplaceOnce(text, "OpDecorate %img0 Binding 1",
                    "OpDecorate %img0 Binding 1\nOpDecorate %img0_alias DescriptorSet 0\nOpDecorate %img0_alias Binding 1");
        ReplaceOnce(text, "%img0 = OpVariable %pimg_sampled UniformConstant",
                    "%img0 = OpVariable %pimg_sampled UniformConstant\n%img0_alias = OpVariable %pimg_sampled UniformConstant");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
        ARMGT_CHECK(has_binding(lods, 3, false));
    }

    // 7. Storage image fallback: OpImageTexelPointer rejects storage image while leaving valid sampled intact.
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%pimg_storage = OpTypePointer UniformConstant %img_storage",
                    "%pimg_storage = OpTypePointer UniformConstant %img_storage\n"
                    "%pimage_u32 = OpTypePointer Image %u32");
        ReplaceOnce(text, "OpImageWrite %t2 %coord %out Lod %mip",
                    "%texel_ptr = OpImageTexelPointer %pimage_u32 %img2 %coord %c0\n"
                    "OpImageWrite %t2 %coord %out Lod %mip");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(!has_binding(lods, 3, false));
        ARMGT_CHECK(has_binding(lods, 1, true));
        ARMGT_CHECK(has_binding(lods, 2, true));
    }

    // 8. Control-flow guard intersection: unguarded fetch after merge drops guard for that access.
    {
        auto text = std::string{kCaptureShapedShader};
        ReplaceOnce(text, "%t2 = OpLoad %img_storage %img2",
                    "%late_lod = OpIAdd %u32 %mip %cm1\n"
                    "%t0_late = OpLoad %img_sampled %img0\n"
                    "%v0_late = OpImageFetch %f32v4 %t0_late %coord Lod %late_lod\n"
                    "%t2 = OpLoad %img_storage %img2");
        const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(text)));
        ARMGT_CHECK(lods.has_value());
        flat[42] = 0;
        // Because %v0_late is unguarded, flat[42] == 0 underflows and must fall back to std::nullopt.
        ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat));
        flat[42] = 2;
        const auto ok = armgt::ResolveComputeImageMipMasks(*lods, 0, 1, true, false, 6, flat);
        ARMGT_CHECK(ok && ok->initialize == (1u << 1));
    }
}

constexpr std::string_view kArrayCopyShader = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %wg %flat %dst %src
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %wg BuiltIn WorkgroupId
OpDecorate %arr ArrayStride 4
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %flat DescriptorSet 0
OpDecorate %flat Binding 0
OpDecorate %flat NonWritable
OpDecorate %dst DescriptorSet 0
OpDecorate %dst Binding 1
OpDecorate %src DescriptorSet 0
OpDecorate %src Binding 2
%void = OpTypeVoid
%u32 = OpTypeInt 32 0
%f32 = OpTypeFloat 32
%u32v3 = OpTypeVector %u32 3
%f32v4 = OpTypeVector %f32 4
%pwg = OpTypePointer Input %u32v3
%arr = OpTypeRuntimeArray %u32
%block = OpTypeStruct %arr
%pblock = OpTypePointer StorageBuffer %block
%pu32 = OpTypePointer StorageBuffer %u32
%img = OpTypeImage %f32 2D 0 1 0 2 Unknown
%sampled = OpTypeImage %f32 2D 0 1 0 1 Unknown
%psampled = OpTypePointer UniformConstant %sampled
%pimg = OpTypePointer UniformConstant %img
%fn = OpTypeFunction %void
%c0 = OpConstant %u32 0
%c6 = OpConstant %u32 6
%offset = OpConstant %u32 40
%src = OpVariable %psampled UniformConstant
%wg = OpVariable %pwg Input
%flat = OpVariable %pblock StorageBuffer
%dst = OpVariable %pimg UniformConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%wgv = OpLoad %u32v3 %wg
%wgz = OpCompositeExtract %u32 %wgv 2
%p7 = OpAccessChain %pu32 %flat %c0 %offset
%idx = OpLoad %u32 %p7
%scaled = OpIMul %u32 %idx %c6
%layer = OpIAdd %u32 %wgz %scaled
%coord = OpCompositeConstruct %u32v3 %c0 %c0 %layer
%tex = OpLoad %img %dst
%input = OpLoad %sampled %src
%value = OpImageFetch %f32v4 %input %coord Lod %c0
OpImageWrite %tex %coord %value
OpReturn
OpFunctionEnd
)";

void CheckArrayCoordinates() {
    const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(kArrayCopyShader)));
    ARMGT_CHECK(lods && lods->size() == 2);
    for (const auto& access : *lods) {
        ARMGT_CHECK(access.sampled == (access.descriptor_binding == 2) && access.write != access.sampled);
        ARMGT_CHECK(!access.from_flat_buffer && access.level_or_dword == 0);
        ARMGT_CHECK(access.layer && access.layer->dword == 40 && access.layer->scale == 6);
    }
}

void CheckArraySliceDispatch(bool mirrored) {
    using namespace armgt;
    constexpr auto source = ImageDispatchFixture::base + 0x4000, destination = source + 0x4000;
    auto stage = MakeStage(Assemble(kArrayCopyShader));
    constexpr auto fmt = MetalGuestTextureFormat::R32Float;
    constexpr auto type = MetalGuestTextureType::Texture2DArray;
    stage.images = {{0, 1, 16, fmt, type, 0, false, true}, {0, 2, 24, fmt, type, 1}};
    ImageDispatchFixture fixture{std::move(stage), mirrored};
    const auto descriptor = [&](unsigned index, std::uint64_t address) {
        const std::array words{std::uint32_t(address >> 8), (4u << 20) | (7u << 26), 0u,
                               (13u << 28) | (8u << 20) | 0xfacu, 7u, 7u << 13, 0u, 0u};
        std::ranges::copy(words, fixture.flat.begin() + index);
        return DecodeMetalGuestTexture(words, fmt, type);
    };
    const auto image = descriptor(24, source);
    ARMGT_CHECK(image && descriptor(16, destination));
    const auto stride = image->GuestLayerBytes(image->mips.front());
    const std::array<float, 2> values{2.5f, 9.75f};
    for (unsigned z = 0; z < values.size(); ++z) {
        ARMGT_CHECK(fixture.memory.WriteDirect(source + (6 + z) * stride, &values[z], sizeof(float)));
    }
    const auto producer_address = mirrored ? fixture.source_mirror : source;
    fixture.memory.MarkGpuWritten(producer_address, stride);
    fixture.flat[40] = 1;
    fixture.Dispatch(2);
    ARMGT_CHECK(fixture.backend.GetTelemetry().ace_batches_submitted == 1);
    for (unsigned z = 0; z < 8; ++z) {
        float actual;
        ARMGT_CHECK(fixture.memory.ReadNonFaulting(destination + z * stride, &actual, sizeof(float)));
        ARMGT_CHECK(actual == (z < 6 ? 0.0f : values[z - 6]));
    }
    ARMGT_CHECK(fixture.memory.IsSubresourceGpuWritten(producer_address, stride));
    fixture.flat[40] = 0;
    fixture.Dispatch(2);
    ARMGT_CHECK(fixture.backend.GetTelemetry().compute_dispatches_encoded == 1);
}

void CheckRectangleStore() {
    using namespace armgt;
    auto shader = std::string{kCaptureShapedShader};
    ReplaceOnce(shader, "%img2\nOpExecutionMode", "%img2 %group %local\nOpExecutionMode");
    ReplaceOnce(shader, "OpDecorate %arr", R"(OpDecorate %group BuiltIn WorkgroupId
OpDecorate %local BuiltIn LocalInvocationId
OpDecorate %arr)");
    ReplaceOnce(shader, "%f32v4 = ", R"(%v3 = OpTypeVector %u32 3
%in3 = OpTypePointer Input %v3
%f32v4 = )");
    ReplaceOnce(shader, "%main = OpFunction", R"(%group = OpVariable %in3 Input
%local = OpVariable %in3 Input
%three = OpConstant %u32 3
%main = OpFunction)");
    ReplaceOnce(shader, "OpImageWrite %t2 %coord", R"(%g = OpLoad %v3 %group
%l = OpLoad %v3 %local
%gx = OpCompositeExtract %u32 %g 0
%gy = OpCompositeExtract %u32 %g 1
%lx = OpCompositeExtract %u32 %l 0
%ly = OpCompositeExtract %u32 %l 1
%sx = OpShiftLeftLogical %u32 %gx %three
%sy = OpShiftLeftLogical %u32 %gy %three
%x = OpIAdd %u32 %sx %lx
%y = OpIAdd %u32 %sy %ly
%xy = OpCompositeConstruct %u32v2 %x %y
OpImageWrite %t2 %xy)");
    const auto prove = [](const std::string& text) {
        std::optional<MetalComputeImageCoverage> coverage;
        ARMGT_CHECK(ResolveComputeImageLods(MakeStage(Assemble(text)), &coverage));
        return coverage;
    };
    auto coverage = prove(shader);
    ARMGT_CHECK(coverage && coverage->descriptor_binding == 3);
    MetalGuestComputeDispatch dispatch{.workgroup_size = {8, 8, 1}, .group_count = {2, 2, 1}};
    ARMGT_CHECK(coverage->Covers(dispatch, {13, 14, 1}, {}, {}));
    ARMGT_CHECK(!coverage->Covers(dispatch, {17, 14, 1}, {}, {}));
    dispatch.group_start[0] = 1;
    ARMGT_CHECK(!coverage->Covers(dispatch, {13, 14, 1}, {}, {}));
    auto conditional = shader;
    ReplaceOnce(conditional, "OpImageWrite %t2", "OpSelectionMerge %done None\nOpBranchConditional %nz %write %done\n%write = OpLabel\nOpImageWrite %t2");
    ReplaceOnce(conditional, "OpReturn", "OpBranch %done\n%done = OpLabel\nOpReturn");
    ARMGT_CHECK(!prove(conditional));
    ReplaceOnce(shader, "%sy %ly", "%sx %ly");
    ARMGT_CHECK(!prove(shader));
}

void Check2DArrayCoverage() {
    using namespace armgt;
    auto shader = std::string{kCaptureShapedShader};
    ReplaceOnce(shader, "%img2\nOpExecutionMode", "%img2 %group %local\nOpExecutionMode");
    ReplaceOnce(shader, "OpDecorate %arr", R"(OpDecorate %group BuiltIn WorkgroupId
OpDecorate %local BuiltIn LocalInvocationId
OpDecorate %arr)");
    ReplaceOnce(shader, "%img_storage = OpTypeImage %f32 2D 0 0 0 2 Unknown",
                "%img_storage = OpTypeImage %f32 2D 0 1 0 2 Unknown");
    ReplaceOnce(shader, "%f32v4 = ", R"(%v3 = OpTypeVector %u32 3
%in3 = OpTypePointer Input %v3
%f32v4 = )");
    ReplaceOnce(shader, "%main = OpFunction", R"(%group = OpVariable %in3 Input
%local = OpVariable %in3 Input
%three = OpConstant %u32 3
%main = OpFunction)");
    ReplaceOnce(shader, "OpImageWrite %t2 %coord", R"(%g = OpLoad %v3 %group
%l = OpLoad %v3 %local
%gx = OpCompositeExtract %u32 %g 0
%gy = OpCompositeExtract %u32 %g 1
%gz = OpCompositeExtract %u32 %g 2
%lx = OpCompositeExtract %u32 %l 0
%ly = OpCompositeExtract %u32 %l 1
%sx = OpShiftLeftLogical %u32 %gx %three
%sy = OpShiftLeftLogical %u32 %gy %three
%x = OpIAdd %u32 %sx %lx
%y = OpIAdd %u32 %sy %ly
%xyz = OpCompositeConstruct %v3 %x %y %gz
OpImageWrite %t2 %xyz)");
    std::optional<MetalComputeImageCoverage> coverage;
    ARMGT_CHECK(ResolveComputeImageLods(MakeStage(Assemble(shader)), &coverage));
    ARMGT_CHECK(coverage && coverage->descriptor_binding == 3 && coverage->dimensions == 3);
    MetalGuestComputeDispatch dispatch{.workgroup_size = {8, 8, 1}, .group_count = {8, 8, 6}};
    ARMGT_CHECK(coverage->Covers(dispatch, {64, 64, 6}, {}, {}));
    ARMGT_CHECK(!coverage->Covers(dispatch, {64, 64, 7}, {}, {}));
    dispatch.group_count[2] = 5;
    ARMGT_CHECK(!coverage->Covers(dispatch, {64, 64, 6}, {}, {}));
}

void CheckSsboGuarded2DArrayCoverage() {
    using namespace armgt;
    static constexpr std::string_view kSsboCubemapShader = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %group %local
OpExecutionMode %main LocalSize 8 8 1
OpDecorate %group BuiltIn WorkgroupId
OpDecorate %local BuiltIn LocalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %ssbo_t Block
OpMemberDecorate %ssbo_t 0 Offset 0
OpDecorate %ssbo DescriptorSet 0
OpDecorate %ssbo Binding 0
OpDecorate %ssbo NonWritable
OpDecorate %img DescriptorSet 0
OpDecorate %img Binding 15
OpDecorate %aux_t Block
OpMemberDecorate %aux_t 0 Offset 56
OpMemberDecorate %aux_t 1 Offset 64
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%f32 = OpTypeFloat 32
%v2u = OpTypeVector %u32 2
%v3u = OpTypeVector %u32 3
%v4f = OpTypeVector %f32 4
%in_v3u = OpTypePointer Input %v3u
%arr = OpTypeRuntimeArray %u32
%ssbo_t = OpTypeStruct %arr
%ptr_ssbo = OpTypePointer StorageBuffer %ssbo_t
%ptr_ssbo_u32 = OpTypePointer StorageBuffer %u32
%aux_t = OpTypeStruct %v2u %v2u
%ptr_aux = OpTypePointer PushConstant %aux_t
%ptr_aux_u32 = OpTypePointer PushConstant %u32
%img_t = OpTypeImage %f32 2D 0 1 0 2 Unknown
%ptr_img = OpTypePointer UniformConstant %img_t
%group = OpVariable %in_v3u Input
%local = OpVariable %in_v3u Input
%ssbo = OpVariable %ptr_ssbo StorageBuffer
%aux = OpVariable %ptr_aux PushConstant
%img = OpVariable %ptr_img UniformConstant
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c3 = OpConstant %u32 3
%c300 = OpConstant %u32 300
%c301 = OpConstant %u32 301
%c302 = OpConstant %u32 302
%c303 = OpConstant %u32 303
%c32768 = OpConstant %u32 32768
%f0 = OpConstant %f32 0
%f_denorm = OpConstant %f32 0x1p-149
%zero4 = OpConstantNull %v4f
%main = OpFunction %void None %fn
%entry = OpLabel
%vb_ptr = OpAccessChain %ptr_aux_u32 %aux %c0 %c0
%vb_word = OpLoad %u32 %vb_ptr
%vb_and = OpBitwiseAnd %u32 %vb_word %c1
%vb_ok = OpINotEqual %bool %vb_and %c0
%len = OpArrayLength %u32 %ssbo 0
%lt300 = OpULessThan %bool %c300 %len
%ok300 = OpLogicalAnd %bool %lt300 %vb_ok
OpSelectionMerge %m300 None
OpBranchConditional %ok300 %v300 %i300
%v300 = OpLabel
%p300 = OpAccessChain %ptr_ssbo_u32 %ssbo %c0 %c300
%ld300 = OpLoad %u32 %p300
OpBranch %m300
%i300 = OpLabel
OpBranch %m300
%m300 = OpLabel
%val300 = OpPhi %u32 %ld300 %v300 %c0 %i300
%lt301 = OpULessThan %bool %c301 %len
%ok301 = OpLogicalAnd %bool %lt301 %vb_ok
OpSelectionMerge %m301 None
OpBranchConditional %ok301 %v301 %i301
%v301 = OpLabel
%p301 = OpAccessChain %ptr_ssbo_u32 %ssbo %c0 %c301
%ld301 = OpLoad %u32 %p301
OpBranch %m301
%i301 = OpLabel
OpBranch %m301
%m301 = OpLabel
%val301 = OpPhi %u32 %ld301 %v301 %c0 %i301
%lt302 = OpULessThan %bool %c302 %len
%ok302 = OpLogicalAnd %bool %lt302 %vb_ok
OpSelectionMerge %m302 None
OpBranchConditional %ok302 %v302 %i302
%v302 = OpLabel
%p302 = OpAccessChain %ptr_ssbo_u32 %ssbo %c0 %c302
%ld302 = OpLoad %u32 %p302
OpBranch %m302
%i302 = OpLabel
OpBranch %m302
%m302 = OpLabel
%val302 = OpPhi %u32 %ld302 %v302 %c0 %i302
%lt303 = OpULessThan %bool %c303 %len
%ok303 = OpLogicalAnd %bool %lt303 %vb_ok
OpSelectionMerge %m303 None
OpBranchConditional %ok303 %v303 %i303
%v303 = OpLabel
%p303 = OpAccessChain %ptr_ssbo_u32 %ssbo %c0 %c303
%ld303 = OpLoad %u32 %p303
OpBranch %m303
%i303 = OpLabel
OpBranch %m303
%m303 = OpLabel
%val303 = OpPhi %u32 %ld303 %v303 %c0 %i303
%g = OpLoad %v3u %group
%l = OpLoad %v3u %local
%gx = OpCompositeExtract %u32 %g 0
%gy = OpCompositeExtract %u32 %g 1
%gz = OpCompositeExtract %u32 %g 2
%lx = OpCompositeExtract %u32 %l 0
%ly = OpCompositeExtract %u32 %l 1
%sx = OpShiftLeftLogical %u32 %gx %c3
%sy = OpShiftLeftLogical %u32 %gy %c3
%x = OpIAdd %u32 %sx %lx
%y = OpIAdd %u32 %sy %ly
%oob_z = OpULessThan %bool %val302 %gz
%oob_y = OpULessThan %bool %val301 %y
%oob_x = OpULessThan %bool %val300 %x
%sel_z = OpSelect %u32 %oob_z %c1 %c0
%sel_y_f = OpSelect %f32 %oob_y %f_denorm %f0
%sel_y = OpBitcast %u32 %sel_y_f
%bor = OpBitwiseOr %u32 %sel_z %sel_y
%oob_zy = OpINotEqual %bool %c0 %bor
%oob = OpLogicalOr %bool %oob_zy %oob_x
%inb = OpLogicalNot %bool %oob
OpSelectionMerge %done None
OpBranchConditional %inb %body %done
%body = OpLabel
%z = OpIAdd %u32 %val303 %gz
%vi_ptr = OpAccessChain %ptr_aux_u32 %aux %c1 %c0
%vi_word = OpLoad %u32 %vi_ptr
%vi_and = OpBitwiseAnd %u32 %vi_word %c32768
%vi_ok = OpINotEqual %bool %vi_and %c0
OpSelectionMerge %after_wr None
OpBranchConditional %vi_ok %do_wr %after_wr
%do_wr = OpLabel
%tex = OpLoad %img_t %img
%xyz = OpCompositeConstruct %v3u %x %y %z
OpImageWrite %tex %xyz %zero4
OpBranch %after_wr
%after_wr = OpLabel
OpBranch %done
%done = OpLabel
OpReturn
OpFunctionEnd
)";
    auto stage = MakeStage(Assemble(kSsboCubemapShader), /*with_flat=*/false);
    stage.bind_shadgt_aux_data = true;
    std::vector<MetalComputeImageCoverage> coverages;
    ARMGT_CHECK(ResolveComputeImageLods(stage, &coverages));
    ARMGT_CHECK(coverages.size() == 1);
    const auto& cov = coverages.front();
    ARMGT_CHECK(cov.descriptor_set == 0 && cov.descriptor_binding == 15 && cov.dimensions == 3);
    MetalGuestComputeDispatch dispatch{.workgroup_size = {8, 8, 1}, .group_count = {8, 8, 6}};
    MetalShadGtAuxData aux{};
    aux.valid_buffers[0] = 1u;
    aux.valid_images[0] = 32768u;
    std::array<std::uint32_t, 304> ssbo{};
    ssbo[300] = 63; ssbo[301] = 63; ssbo[302] = 5; ssbo[303] = 0;
    const auto lookup = [&](std::uint32_t set, std::uint32_t binding, std::uint32_t dword) -> std::optional<std::uint32_t> {
        if (set == 0 && binding == 0 && dword < ssbo.size()) return ssbo[dword];
        return std::nullopt;
    };
    ARMGT_CHECK(cov.Covers(dispatch, {64, 64, 6}, {}, aux, lookup));
    // Non-zero z_offset must fail coverage.
    ssbo[303] = 6;
    ARMGT_CHECK(!cov.Covers(dispatch, {64, 64, 6}, {}, aux, lookup));
    ssbo[303] = 0;
    // Too-small SSBO bound must fail coverage.
    ssbo[301] = 62;
    ARMGT_CHECK(!cov.Covers(dispatch, {64, 64, 6}, {}, aux, lookup));
    ssbo[301] = 63;
    // Missing valid_buffers bit must fail coverage.
    aux.valid_buffers[0] = 0u;
    ARMGT_CHECK(!cov.Covers(dispatch, {64, 64, 6}, {}, aux, lookup));
}

void CheckCapturedRectangle(const armgt::MetalVerifiedShaderStage& stage, std::vector<std::uint32_t> flat) {
    using namespace armgt;
    std::optional<MetalComputeImageCoverage> coverage;
    ARMGT_CHECK(ResolveComputeImageLods(stage, &coverage));
    ARMGT_CHECK(coverage && coverage->descriptor_set == 0 && coverage->descriptor_binding == 3);
    MetalGuestComputeDispatch dispatch{.workgroup_size = {8, 8, 1}, .group_count = {120, 68, 1}};
    MetalShadGtAuxData aux{};
    ARMGT_CHECK(!coverage->Covers(dispatch, {960, 540, 1}, flat, aux));
    aux.valid_images[0] = 4;
    ARMGT_CHECK(coverage->Covers(dispatch, {960, 540, 1}, flat, aux));
    auto too_small = dispatch;
    --too_small.group_count[1];
    ARMGT_CHECK(!coverage->Covers(too_small, {960, 540, 1}, flat, aux));
    flat[40] = 958;
    ARMGT_CHECK(!coverage->Covers(dispatch, {960, 540, 1}, flat, aux));
}

void CheckVertexOutputLodResolution() {
    // Vertex shader loading dynamic LOD from a single-member StorageBuffer OpTypeStruct
    // wrapping OpTypeRuntimeArray<f32> and passing it through an OpPhi into Output location 1.3.
    static constexpr std::string_view kVsPhiLod = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %buf %out1
OpDecorate %arr ArrayStride 4
OpMemberDecorate %st 0 Offset 0
OpDecorate %st Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 2
OpDecorate %out1 Location 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%f32 = OpTypeFloat 32
%u32 = OpTypeInt 32 0
%bool = OpTypeBool
%f32v4 = OpTypeVector %f32 4
%arr = OpTypeRuntimeArray %f32
%st = OpTypeStruct %arr
%pst = OpTypePointer StorageBuffer %st
%pf32_sb = OpTypePointer StorageBuffer %f32
%pf32v4_out = OpTypePointer Output %f32v4
%buf = OpVariable %pst StorageBuffer
%out1 = OpVariable %pf32v4_out Output
%c0 = OpConstant %u32 0
%c5 = OpConstant %u32 5
%f0 = OpConstant %f32 0.0
%true = OpConstantTrue %bool
%main = OpFunction %void None %fn
%entry = OpLabel
OpSelectionMerge %merge None
OpBranchConditional %true %then %else
%then = OpLabel
%ptr = OpAccessChain %pf32_sb %buf %c0 %c5
%val = OpLoad %f32 %ptr
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%phi = OpPhi %f32 %val %then %f0 %else
%vec = OpCompositeConstruct %f32v4 %f0 %f0 %f0 %phi
OpStore %out1 %vec
OpReturn
OpFunctionEnd
)";
    const auto lod = armgt::ResolveVertexOutputLod(Assemble(kVsPhiLod), 1, 3);
    ARMGT_CHECK(lod.has_value());
    ARMGT_CHECK(!lod->is_const);
    ARMGT_CHECK(lod->also_zero);
    ARMGT_CHECK(lod->dynamic.buf_set == 0);
    ARMGT_CHECK(lod->dynamic.buf_binding == 2);
    ARMGT_CHECK(lod->dynamic.byte_offset == 20);
    ARMGT_CHECK(lod->dynamic.kind == armgt::MetalGraphicsDynamicLod::Kind::Float32);

    // Same pattern with OpTypeRuntimeArray<vec4> (stride 16, component 2 -> offset 16*3 + 8 = 56).
    static constexpr std::string_view kVsVec4Lod = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %buf %out1
OpDecorate %arr ArrayStride 16
OpMemberDecorate %st 0 Offset 0
OpDecorate %st Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 4
OpDecorate %out1 Location 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%f32 = OpTypeFloat 32
%u32 = OpTypeInt 32 0
%f32v4 = OpTypeVector %f32 4
%arr = OpTypeRuntimeArray %f32v4
%st = OpTypeStruct %arr
%pst = OpTypePointer StorageBuffer %st
%pf32_sb = OpTypePointer StorageBuffer %f32
%pf32v4_out = OpTypePointer Output %f32v4
%buf = OpVariable %pst StorageBuffer
%out1 = OpVariable %pf32v4_out Output
%c0 = OpConstant %u32 0
%c3 = OpConstant %u32 3
%c2 = OpConstant %u32 2
%f0 = OpConstant %f32 0.0
%main = OpFunction %void None %fn
%entry = OpLabel
%ptr = OpAccessChain %pf32_sb %buf %c0 %c3 %c2
%val = OpLoad %f32 %ptr
%vec = OpCompositeConstruct %f32v4 %f0 %f0 %f0 %val
OpStore %out1 %vec
OpReturn
OpFunctionEnd
)";
    const auto vlod = armgt::ResolveVertexOutputLod(Assemble(kVsVec4Lod), 1, 3);
    ARMGT_CHECK(vlod.has_value());
    ARMGT_CHECK(!vlod->is_const);
    ARMGT_CHECK(vlod->dynamic.buf_set == 0);
    ARMGT_CHECK(vlod->dynamic.buf_binding == 4);
    ARMGT_CHECK(vlod->dynamic.byte_offset == 56);
}

void CheckSampledExplicitLodComputeMipMasks() {
    // Matches GT7's mip-chain downsample compute shaders (OpImageQuerySizeLod + OpSampledImage +
    // OpImageSampleExplicitLod Lod 0.0 on a sampled 2D image alongside storage mip writes).
    static constexpr const char* kDownsampleSpv = R"(
OpCapability Shader
OpCapability ImageQuery
OpCapability StorageImageWriteWithoutFormat
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %img0 %out1 %samp0
OpExecutionMode %main LocalSize 8 8 1
OpDecorate %img0 DescriptorSet 0
OpDecorate %img0 Binding 0
OpDecorate %out1 DescriptorSet 0
OpDecorate %out1 Binding 1
OpDecorate %samp0 DescriptorSet 0
OpDecorate %samp0 Binding 3
%void = OpTypeVoid
%fn = OpTypeFunction %void
%f32 = OpTypeFloat 32
%u32 = OpTypeInt 32 0
%u32v2 = OpTypeVector %u32 2
%f32v2 = OpTypeVector %f32 2
%f32v4 = OpTypeVector %f32 4
%img_t = OpTypeImage %f32 2D 0 0 0 1 Unknown
%simg_t = OpTypeSampledImage %img_t
%out_t = OpTypeImage %f32 2D 0 0 0 2 Unknown
%smp_t = OpTypeSampler
%pimg = OpTypePointer UniformConstant %img_t
%pout = OpTypePointer UniformConstant %out_t
%psmp = OpTypePointer UniformConstant %smp_t
%img0 = OpVariable %pimg UniformConstant
%out1 = OpVariable %pout UniformConstant
%samp0 = OpVariable %psmp UniformConstant
%u0 = OpConstant %u32 0
%f0 = OpConstant %f32 0.0
%uv = OpConstantComposite %f32v2 %f0 %f0
%xy = OpConstantComposite %u32v2 %u0 %u0
%main = OpFunction %void None %fn
%entry = OpLabel
%i_q = OpLoad %img_t %img0
%sz = OpImageQuerySizeLod %u32v2 %i_q %u0
%i_s = OpLoad %img_t %img0
%s = OpLoad %smp_t %samp0
%si = OpSampledImage %simg_t %i_s %s
%tx = OpImageSampleExplicitLod %f32v4 %si %uv Lod %f0
%o = OpLoad %out_t %out1
OpImageWrite %o %xy %tx
OpReturn
OpFunctionEnd
)";
    const auto lods = armgt::ResolveComputeImageLods(MakeStage(Assemble(kDownsampleSpv)));
    ARMGT_CHECK(lods.has_value());
    armgt::MetalGuestSampler smp{};
    smp.mip_filter = armgt::MetalGuestMipFilter::Linear;
    smp.min_lod = 0.0f;
    smp.max_lod = 15.0f;
    const auto lookup = [&](std::uint32_t set, std::uint32_t bind) -> const armgt::MetalGuestSampler* {
        return (set == 0 && bind == 3) ? &smp : nullptr;
    };
    // Without sampler lookup, conservatively rejects.
    ARMGT_CHECK(!armgt::ResolveComputeImageMipMasks(*lods, 0, 0, true, false, 9, {}).has_value());
    // Lod 0.0 with Linear sampler [0..15] only touches mip 0.
    const auto m0 = armgt::ResolveComputeImageMipMasks(*lods, 0, 0, true, false, 9, {}, lookup);
    ARMGT_CHECK(m0.has_value() && m0->initialize == 0x1u && m0->writeback == 0u);
    // Sampler min_lod = 2.0 shifts Lod 0.0 to mip 2 only.
    smp.min_lod = 2.0f;
    const auto m2 = armgt::ResolveComputeImageMipMasks(*lods, 0, 0, true, false, 9, {}, lookup);
    ARMGT_CHECK(m2.has_value() && m2->initialize == 0x4u && m2->writeback == 0u);
    // Sampler min_lod = 1.5 with Linear touches mips 1 and 2.
    smp.min_lod = 1.5f;
    const auto m12 = armgt::ResolveComputeImageMipMasks(*lods, 0, 0, true, false, 9, {}, lookup);
    ARMGT_CHECK(m12.has_value() && m12->initialize == 0x6u && m12->writeback == 0u);
    // Sampler MipFilter::None always selects mip 0 even with min_lod = 1.5.
    smp.mip_filter = armgt::MetalGuestMipFilter::None;
    const auto mnone = armgt::ResolveComputeImageMipMasks(*lods, 0, 0, true, false, 9, {}, lookup);
    ARMGT_CHECK(mnone.has_value() && mnone->initialize == 0x1u && mnone->writeback == 0u);
}

void CheckGraphicsImageBufferGuards() {
    constexpr const char* kGuardedFrag = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %ssbo %img_guarded %img_unguarded %samp %out_color
OpExecutionMode %main OriginUpperLeft
OpDecorate %arr ArrayStride 4
OpDecorate %buf_st Block
OpMemberDecorate %buf_st 0 Offset 0
OpDecorate %ssbo DescriptorSet 0
OpDecorate %ssbo Binding 0
OpDecorate %ssbo NonWritable
OpDecorate %img_guarded DescriptorSet 0
OpDecorate %img_guarded Binding 4
OpDecorate %img_unguarded DescriptorSet 0
OpDecorate %img_unguarded Binding 5
OpDecorate %samp DescriptorSet 0
OpDecorate %samp Binding 8
OpDecorate %out_color Location 0
%void = OpTypeVoid
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%f32 = OpTypeFloat 32
%f32v2 = OpTypeVector %f32 2
%f32v4 = OpTypeVector %f32 4
%arr = OpTypeRuntimeArray %u32
%buf_st = OpTypeStruct %arr
%pbuf = OpTypePointer StorageBuffer %buf_st
%pu32 = OpTypePointer StorageBuffer %u32
%img_t = OpTypeImage %f32 2D 0 0 0 1 Unknown
%pimg = OpTypePointer UniformConstant %img_t
%smp_t = OpTypeSampler
%psmp = OpTypePointer UniformConstant %smp_t
%simg_t = OpTypeSampledImage %img_t
%pout = OpTypePointer Output %f32v4
%fn = OpTypeFunction %void
%u0 = OpConstant %u32 0
%u16 = OpConstant %u32 16
%f0 = OpConstant %f32 0
%uv = OpConstantNull %f32v2
%zero4 = OpConstantNull %f32v4
%ssbo = OpVariable %pbuf StorageBuffer
%img_guarded = OpVariable %pimg UniformConstant
%img_unguarded = OpVariable %pimg UniformConstant
%samp = OpVariable %psmp UniformConstant
%out_color = OpVariable %pout Output
%main = OpFunction %void None %fn
%entry = OpLabel
%len = OpArrayLength %u32 %ssbo 0
%inb = OpULessThan %bool %u16 %len
OpSelectionMerge %phi_blk None
OpBranchConditional %inb %ld_blk %z_blk
%ld_blk = OpLabel
%ptr = OpAccessChain %pu32 %ssbo %u0 %u16
%ldv = OpLoad %u32 %ptr
OpBranch %phi_blk
%z_blk = OpLabel
OpBranch %phi_blk
%phi_blk = OpLabel
%word = OpPhi %u32 %ldv %ld_blk %u0 %z_blk
%wf = OpBitcast %f32 %word
%cond = OpFOrdGreaterThan %bool %wf %f0
%su = OpLoad %smp_t %samp
%iu = OpLoad %img_t %img_unguarded
%siu = OpSampledImage %simg_t %iu %su
%cu = OpImageSampleImplicitLod %f32v4 %siu %uv
OpSelectionMerge %merge None
OpBranchConditional %cond %then %merge
%then = OpLabel
%ig = OpLoad %img_t %img_guarded
%sig = OpSampledImage %simg_t %ig %su
%cg = OpImageSampleImplicitLod %f32v4 %sig %uv
OpBranch %merge
%merge = OpLabel
%res = OpPhi %f32v4 %cg %then %cu %phi_blk
OpStore %out_color %res
OpReturn
OpFunctionEnd
)";
    auto stage = MakeStage(Assemble(kGuardedFrag));
    stage.program.orb_hash = 0x12345678ull;
    const auto* usages = armgt::GraphicsImageSampleUsage(stage);
    ARMGT_CHECK(usages != nullptr);
    const auto find_b = [&](std::uint32_t b) {
        return std::ranges::find(*usages, b, &armgt::MetalGraphicsImageSampleUsage::descriptor_binding);
    };
    const auto it_g = find_b(4);
    const auto it_u = find_b(5);
    ARMGT_CHECK(it_g != usages->end() && it_u != usages->end());
    ARMGT_CHECK(it_g->paired_samplers.count() == 1 && it_g->paired_samplers[8]);
    ARMGT_CHECK(it_u->paired_samplers == it_g->paired_samplers);
    ARMGT_CHECK(it_g->guards.size() == 1);
    ARMGT_CHECK(it_g->guards[0].buf_set == 0 && it_g->guards[0].buf_binding == 0 &&
                it_g->guards[0].byte_offset == 64 &&
                it_g->guards[0].compare == armgt::MetalGraphicsBufferGuard::Compare::FloatGreaterThanZero);
    ARMGT_CHECK(it_u->guards.empty());

    // Without NonWritable decoration on StorageBuffer, guard must not be emitted.
    auto writable_text = std::string{kGuardedFrag};
    ReplaceOnce(writable_text, "OpDecorate %ssbo NonWritable\n", "");
    auto wstage = MakeStage(Assemble(writable_text));
    wstage.program.orb_hash = 0x12345679ull;
    const auto* wusages = armgt::GraphicsImageSampleUsage(wstage);
    ARMGT_CHECK(wusages != nullptr);
    const auto wit_g = std::ranges::find(*wusages, 4u, &armgt::MetalGraphicsImageSampleUsage::descriptor_binding);
    ARMGT_CHECK(wit_g != wusages->end() && wit_g->guards.empty());
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view{argv[1]} == "--dispatch") {
        CheckGuardedImageDispatch();
        CheckArraySliceDispatch(false);
        CheckArraySliceDispatch(true);
        return 0;
    }
    CheckCaptureShapedValidVariants();
    CheckSpecializedGraphicsMipUsage();
    CheckConservativeRejections();
    CheckArrayCoordinates();
    CheckRectangleStore();
    Check2DArrayCoverage();
    CheckSsboGuarded2DArrayCoverage();
    CheckVertexOutputLodResolution();
    CheckSampledExplicitLodComputeMipMasks();
    CheckGraphicsImageBufferGuards();

    if (argc == 1) return 0;
    ARMGT_CHECK(argc == 3 || argc == 5);
    auto captured = MakeStage(ReadWords(argv[1]));
    captured.bind_shadgt_aux_data = true;
    Verify95ec2759Proof(captured, ReadWords(argv[2]));
    CheckCapturedRectangle(captured, ReadWords(argv[2]));
    if (argc == 5) {
        using namespace armgt;
        auto volume = MakeStage(ReadWords(argv[3]));
        volume.bind_shadgt_aux_data = true;
        std::optional<MetalComputeImageCoverage> coverage;
        ARMGT_CHECK(ResolveComputeImageLods(volume, &coverage));
        ARMGT_CHECK(coverage && coverage->dimensions == 3 && coverage->descriptor_binding == 2);
        auto flat = ReadWords(argv[4]);
        MetalGuestComputeDispatch grid{.workgroup_size = {4, 4, 4}, .group_count = {30, 17, 32}};
        MetalShadGtAuxData aux{};
        ARMGT_CHECK(!coverage->Covers(grid, {120, 67, 128}, flat, aux));
        aux.valid_images[0] = 2;
        ARMGT_CHECK(coverage->Covers(grid, {120, 67, 128}, flat, aux));
        --grid.group_count[2];
        ARMGT_CHECK(!coverage->Covers(grid, {120, 67, 128}, flat, aux));
        ++grid.group_count[2];
        flat[34] = 126;
        ARMGT_CHECK(!coverage->Covers(grid, {120, 67, 128}, flat, aux));
    }
    return 0;
}
