#include "armgt/vulkan_context.hpp"
#include "test_check.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

#ifdef ARMGT_HAVE_SHADGT_ARM64
#include "armgt/shadgt_recompiler_bridge.hpp"
#endif

int main() {
    armgt::VulkanContext vk;
    const auto st = vk.Initialize();
    if (st != armgt::Status::Ok) {
        std::fprintf(stderr, "[FAIL] test_arm64_moltenvk: %s\n", vk.LastError().c_str());
        return 1;
    }

    const auto& info = vk.Info();
    ARMGT_CHECK(info.initialized);
#if defined(__aarch64__) || defined(_M_ARM64)
    ARMGT_CHECK(info.native_arm64);
#endif

    // Warmup + measure 20 native arm64 Vulkan queue submits directly on Metal (no Wine / no Rosetta).
    ARMGT_CHECK(vk.SubmitNoopAndWait() == armgt::Status::Ok);
    std::vector<std::uint64_t> times_ns;
    times_ns.reserve(20);
    for (int i = 0; i < 20; ++i) {
        std::uint64_t ns = 0;
        ARMGT_CHECK(vk.SubmitNoopAndWait(&ns) == armgt::Status::Ok);
        times_ns.push_back(ns);
    }
    std::sort(times_ns.begin(), times_ns.end());
    const double p50_us = static_cast<double>(times_ns[times_ns.size() / 2]) / 1000.0;

    std::printf("[PASS] test_arm64_moltenvk: native %s on \"%s\" via %s (vkQueueSubmit+Wait p50=%.2f us)\n",
                info.native_arm64 ? "arm64" : "other",
                info.device_name.c_str(),
                info.loader_path.c_str(),
                p50_us);

#ifdef ARMGT_HAVE_SHADGT_ARM64
    // Compile a real PS4 GCN compute shader (s_endpgm = 0xBF810000) to SPIR-V on native arm64
    // using RyGT7's pinned shadGT recompiler, then load it into arm64 MoltenVK!
    std::vector<std::uint32_t> spirv;
    std::string err;
    const bool ok = armgt::CompileMinimalGcnComputeToSpirv(spirv, err);
    if (!ok) {
        std::fprintf(stderr, "[FAIL] shadGT arm64 GCN->SPIR-V compile failed: %s\n", err.c_str());
        return 1;
    }
    ARMGT_CHECK(spirv.size() >= 5 && spirv[0] == 0x07230203u); // SPIR-V magic
    const auto mod_st = vk.VerifySpirvModule(spirv);
    if (mod_st != armgt::Status::Ok) {
        std::fprintf(stderr, "[FAIL] MoltenVK rejected arm64-compiled SPIR-V: %s\n", vk.LastError().c_str());
        return 1;
    }
    std::printf("[PASS] test_arm64_moltenvk: shadGT arm64 recompiler emitted %zu-word SPIR-V, accepted by arm64 MoltenVK!\n",
                spirv.size());
#endif

    return 0;
}
