#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/shadgt_recompiler_bridge.hpp"
#include "metal_display_detile.metal"
#include "test_check.hpp"

#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::vector<std::uint8_t> ReadCapturedPixels(const std::string& path) {
    const auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.data()), path.size(), false);
    ARMGT_CHECK(url);
    const auto source = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    ARMGT_CHECK(source);
    const auto image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
    CFRelease(source);
    ARMGT_CHECK(image);
    const auto pixels = CGDataProviderCopyData(CGImageGetDataProvider(image));
    CGImageRelease(image);
    ARMGT_CHECK(pixels && CFDataGetLength(pixels) > 0);
    const auto* begin = CFDataGetBytePtr(pixels);
    std::vector<std::uint8_t> copy(begin, begin + CFDataGetLength(pixels));
    CFRelease(pixels);
    return copy;
}

void CheckVideoOutRegistration() {
    armgt::DirectMetalBackend metal;
    const auto handle = metal.VideoOutOpen();
    const std::uint64_t addresses[]{0x7201800000ull, 0x7202000000ull};
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, 0, addresses, 2, 1280, 720, 1280,
                                             0x80000000u, 1) == 0);
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, 15, addresses, 1, 1366, 768, 1366,
                                             0x80002200u, 0) == 0);
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, 15, addresses, 2, 1280, 720, 1280,
                                             0x80000000u, 1) < 0);
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, std::numeric_limits<int>::max(), addresses,
                                             2, 1280, 720, 1280, 0x80000000u, 1) < 0);
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, 3, addresses, 1, 1280, 720, 1279,
                                             0x80000000u, 1) < 0);
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, 3, addresses, 1, 1920, 1080, 1920,
                                             0x88000000u, 0) == 0);
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, 4, addresses, 1, 1280, 720, 1280,
                                             0xC1060000u, 1) < 0);
    ARMGT_CHECK(!metal.VideoOutSubmitFlip(handle, 0, 0, false));
}

void CheckGuestCompute(armgt::DirectMetalBackend& metal, std::uint64_t guest_base,
                       std::uint32_t* guest_words) {
    constexpr std::size_t kProgram = 0x100;
    constexpr std::size_t kRead = 0x120;
    constexpr std::size_t kRing = 0x140;
    constexpr std::uint32_t kRingSize = 32;
    std::array<std::uint32_t, kRing + kRingSize - kProgram> original{};
    std::copy_n(guest_words + kProgram, original.size(), original.begin());
    const std::uint64_t program_addr = guest_base + kProgram * sizeof(std::uint32_t);
    const std::uint64_t ring_addr = guest_base + kRing * sizeof(std::uint32_t);
    const std::uint64_t read_addr = guest_base + kRead * sizeof(std::uint32_t);
    constexpr std::array binary{0xbf810000u, 0x5362724fu, 0x00726468u, 0x00000400u,
                                0u, 0u, 0u, 0u, 0u};
    std::ranges::copy(binary, guest_words + kProgram);
    const std::array setup{0xc0027602u, 0x20cu, static_cast<std::uint32_t>(program_addr >> 8),
                          static_cast<std::uint32_t>(program_addr >> 40),
                          0xc0027602u, 0x212u, 0u, 0x80u,
                          0xc0037602u, 0x207u, 64u, 1u, 1u};
    constexpr std::array dispatch{0xc0031502u, 1u, 1u, 1u, 1u};

    const auto before = metal.GetTelemetry();
    metal.MapComputeQueue(0, 0, ring_addr, read_addr, kRingSize);
    ARMGT_CHECK(guest_words[kRead] == 0);
    metal.SubmitAsc(1, setup.data(), 2);
    ARMGT_CHECK(guest_words[kRead] == 2);
    metal.SubmitAsc(1, setup.data() + 2, setup.size() - 2);
    ARMGT_CHECK(guest_words[kRead] == setup.size());
    metal.SubmitAsc(1, dispatch.data(), dispatch.size());
    ARMGT_CHECK(guest_words[kRead] == setup.size() + dispatch.size());

    std::array<std::uint32_t, 12> padding;
    padding.fill(0x80000000u);
    metal.SubmitAsc(1, padding.data(), padding.size());
    ARMGT_CHECK(guest_words[kRead] == 30);
    std::copy_n(dispatch.begin(), 2, guest_words + kRing + 30);
    std::copy(dispatch.begin() + 2, dispatch.end(), guest_words + kRing);
    metal.DingDong(1, 3);
    ARMGT_CHECK(guest_words[kRead] == 3);
    const auto after = metal.GetTelemetry();
    ARMGT_CHECK(after.spirv_to_msl_compiles == before.spirv_to_msl_compiles + 1);
    ARMGT_CHECK(after.command_buffers_submitted == before.command_buffers_submitted + 2);

    guest_words[kProgram] = 0;
    metal.SubmitAsc(1, dispatch.data(), dispatch.size());
    ARMGT_CHECK(guest_words[kRead] == 3);
    ARMGT_CHECK(metal.GetTelemetry().command_buffers_submitted == after.command_buffers_submitted);
    std::ranges::copy(original, guest_words + kProgram);
}

void CheckComputePublication(armgt::DirectMetalBackend& metal, std::uint64_t guest_base,
                             std::uint32_t* guest_words) {
    constexpr std::size_t kRead = 0x180;
    constexpr std::size_t kGate = 0x181;
    constexpr std::size_t kFence = 0x182;
    constexpr std::size_t kAfter = 0x183;
    constexpr std::size_t kRoot = 0x190;
    constexpr std::size_t kChild = 0x1a0;
    constexpr std::size_t kRing = 0x1c0;
    const auto guest_addr = [&](auto index) { return guest_base + index * sizeof(std::uint32_t); };
    const auto ib = [&](auto index, std::uint32_t size) {
        return std::array{0xc0023f02u, std::uint32_t(guest_addr(index)),
                          std::uint32_t(guest_addr(index) >> 32), 0x800000u | size};
    };
    const auto fence = [&](auto index, std::uint32_t value) {
        return std::array{0xc0054902u, 0x62fu, 0x20000000u, std::uint32_t(guest_addr(index)),
                          std::uint32_t(guest_addr(index) >> 32), value, 0u};
    };
    const std::array wait{0xc0053c02u, 0x13u, std::uint32_t(guest_addr(kGate)),
                          std::uint32_t(guest_addr(kGate) >> 32), 0x80000000u, 0x80000000u, 10u};
    const auto release = fence(kFence, 1);
    std::array<std::uint32_t, kChild + release.size() - kRead> original;
    std::copy_n(guest_words + kRead, original.size(), original.begin());
    const auto unpublished_child = ib(kChild, 0);
    guest_words[kGate] = guest_words[kFence] = guest_words[kAfter] = 0;
    std::ranges::copy(wait, guest_words + kRoot);
    std::ranges::copy(unpublished_child, guest_words + kRoot + wait.size());

    metal.MapComputeQueue(0, 0, guest_addr(kRing), guest_addr(kRead), 32);
    auto root = ib(kRoot, wait.size() + unpublished_child.size());
    const std::array wait_for_fence{0xc0053c02u, 0x13u, std::uint32_t(guest_addr(kFence)),
                                    std::uint32_t(guest_addr(kFence) >> 32), 1u, 0xffffffffu, 10u};
    const auto after = fence(kAfter, 2);
    std::vector<std::uint32_t> trailing(wait_for_fence.begin(), wait_for_fence.end());
    trailing.insert(trailing.end(), after.begin(), after.end());
    metal.SubmitAsc(1, root.data(), root.size());
    metal.SubmitAsc(1, trailing.data(), trailing.size());
    ARMGT_CHECK(guest_words[kRead] == 0);
    ARMGT_CHECK(guest_words[kFence] == 0 && guest_words[kAfter] == 0);
    ARMGT_CHECK(!metal.SubmissionIdle());
    root.fill(0xffffffffu);
    std::ranges::fill(trailing, 0xffffffffu);

    const auto ready_child = ib(kChild, release.size());
    std::ranges::copy(release, guest_words + kChild);
    std::ranges::copy(ready_child, guest_words + kRoot + wait.size());
    std::atomic_ref<std::uint32_t>{guest_words[kGate]}.store(0x80000000u, std::memory_order_release);
    ARMGT_CHECK(metal.PollCompletions());
    ARMGT_CHECK(guest_words[kFence] == 1 && guest_words[kAfter] == 2);
    ARMGT_CHECK(guest_words[kRead] == root.size() + trailing.size());
    ARMGT_CHECK(metal.SubmissionIdle());
    // Reuse the exact same ring and read pointer with an old wait and a partial packet.
    guest_words[kGate] = guest_words[kFence] = guest_words[kAfter] = 0;
    metal.SubmitAsc(1, wait.data(), wait.size());
    metal.SubmitAsc(1, release.data(), release.size());
    metal.SubmitAsc(1, release.data(), 1);
    metal.UnmapComputeQueue(1);
    const auto old_read = guest_words[kRead];
    metal.SubmitAsc(1, after.data(), after.size());
    ARMGT_CHECK(guest_words[kRead] == old_read && guest_words[kAfter] == 0);
    metal.MapComputeQueue(0, 0, guest_addr(kRing), guest_addr(kRead), 32);
    ARMGT_CHECK(guest_words[kRead] == 0);
    metal.SubmitAsc(1, after.data(), after.size());
    ARMGT_CHECK(guest_words[kRead] == after.size() && guest_words[kAfter] == 2);
    ARMGT_CHECK(guest_words[kFence] == 0);
    std::atomic_ref<std::uint32_t>{guest_words[kGate]}.store(0x80000000u, std::memory_order_release);
    ARMGT_CHECK(metal.PollCompletions());
    ARMGT_CHECK(guest_words[kFence] == 1 && guest_words[kRead] == after.size());

    // The end offset can address the ring's one-past-end boundary before wrapping to zero.
    std::array<std::uint32_t, 32> original_ring;
    std::copy_n(guest_words + kRing, original_ring.size(), original_ring.begin());
    metal.UnmapComputeQueue(1);
    metal.MapComputeQueue(0, 0, guest_addr(kRing), guest_addr(kRead), 32);
    std::fill_n(guest_words + kRing, original_ring.size(), 0x80000000u);
    std::ranges::copy(after, guest_words + kRing);
    guest_words[kAfter] = 0;
    metal.DingDong(1, 32);
    ARMGT_CHECK(guest_words[kRead] == 0 && guest_words[kAfter] == 2);
    guest_words[kAfter] = 0;
    metal.DingDong(1, 32);
    metal.DingDong(1, 0);
    ARMGT_CHECK(guest_words[kAfter] == 0);
    metal.DingDong(1, 32);
    ARMGT_CHECK(guest_words[kAfter] == 2);
    metal.UnmapComputeQueue(1);
    std::ranges::copy(original_ring, guest_words + kRing);
    std::ranges::copy(original, guest_words + kRead);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--video-out-registration") {
        CheckVideoOutRegistration();
        return 0;
    }
    const std::string game_dir =
        (argc > 1) ? argv[1] : "/Volumes/SSD/gt7/rygt7-upstream/menu-perf-mac-local/stage/app0";
    char directory[] = "/tmp/armgt-direct-metal-XXXXXX";
    ARMGT_CHECK(::mkdtemp(directory));
    const auto temporary = std::filesystem::path(directory);
    const std::string out_png = argc > 2 ? argv[2] : (temporary / "scanout.png").string();

    // 1. Create a 16 KiB-aligned shared backing file mapped 1:1 in GT7's GuestArena (0x7200000000).
    const std::string backing_path = (temporary / "uma.bin").string();
    const std::size_t uma_size = 64 * 1024;
    {
        int fd = ::open(backing_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        ARMGT_CHECK(fd >= 0);
        ARMGT_CHECK(::ftruncate(fd, static_cast<off_t>(uma_size)) == 0);
        ::close(fd);
    }

    armgt::GuestMemoryMap mem_map;
    constexpr std::uint64_t kGuestBase = 0x7201000000ull;
    ARMGT_CHECK(mem_map.MapRegion(0, kGuestBase, uma_size, 0,
                                  0x3u,
                                  backing_path.c_str(), true) == armgt::Status::Ok);

    // Seed UMA memory with a known pattern.
    std::uint32_t* guest_u32 = reinterpret_cast<std::uint32_t*>(mem_map.Translate(kGuestBase, uma_size));
    ARMGT_CHECK(guest_u32 != nullptr);
    const std::size_t word_count = uma_size / sizeof(std::uint32_t);
    for (std::size_t i = 0; i < word_count; ++i) {
        guest_u32[i] = static_cast<std::uint32_t>(0xA5000000u + i);
    }

    // 2. Initialize Direct Metal Backend (ZERO MoltenVK / Vulkan loaded!).
    armgt::MetalBackendConfig cfg{};
    cfg.window_width = 1280;
    cfg.window_height = 720;
    cfg.window_title = "armGT Direct Metal Backend - Gran Turismo 7 (Zero MoltenVK)";
    cfg.game_dir = game_dir;
    cfg.create_window = true;
    cfg.compile_empty_compute = &armgt::CompileMinimalGcnComputeToSpirv;

    armgt::DirectMetalBackend metal;
    const bool init_ok = metal.Initialize(cfg, &mem_map);
    if (!init_ok) {
        std::fprintf(stderr, "DirectMetalBackend::Initialize failed: %s\n", metal.LastError().c_str());
    }
    ARMGT_CHECK(init_ok);
    CheckGuestCompute(metal, kGuestBase, guest_u32);
    CheckComputePublication(metal, kGuestBase, guest_u32);

    // 3. Recompile PS4 GCN shader -> SPIR-V (shadGT arm64) -> MSL (SPIRV-Cross) -> native MTLComputePipelineState!
    std::vector<std::uint32_t> spirv;
    std::string err;
    ARMGT_CHECK(armgt::CompileMinimalGcnComputeToSpirv(spirv, err));
    ARMGT_CHECK(!spirv.empty());

    armgt::MetalComputePipelineHandle pso{};
    const bool comp_ok = metal.CompileSpirvComputePipeline(spirv, pso, err);
    if (!comp_ok) {
        std::fprintf(stderr, "CompileSpirvComputePipeline failed: %s\n", err.c_str());
    }
    ARMGT_CHECK(comp_ok);
    ARMGT_CHECK(pso.opaque != nullptr);
    ARMGT_CHECK(!pso.msl_source.empty());
    ARMGT_CHECK(metal.DispatchCompute(pso, {1, 1, 1}, {}, err));
    metal.DestroyComputePipeline(pso);

    // GCN: v_mov_b32 v0, literal; buffer_store_dword v0, off, s[0:3], 0; s_endpgm.
    constexpr std::uint32_t stored_word = 0x1A2B3C4D;
    constexpr std::uint32_t store_code[]{0x7E0002FF, stored_word, 0xE0700000, 0x80000000,
                                         0xBF810000};
    constexpr std::uint32_t descriptor[]{1, 0, 4, 0};
    ARMGT_CHECK(armgt::CompileGcnComputeToSpirv(store_code, std::size(store_code), 1, 1, 1,
                                              spirv, err, descriptor));
    ARMGT_CHECK(metal.CompileSpirvComputePipeline(spirv, pso, err));
    const armgt::MetalComputeBuffer buffer{0, 0, kGuestBase, uma_size};
    ARMGT_CHECK(!metal.DispatchCompute(pso, {1, 1, 1}, {}, err));
    ARMGT_CHECK(guest_u32[0] == 0xA5000000u);
    if (!metal.DispatchCompute(pso, {1, 1, 1}, std::span{&buffer, 1}, err)) {
        std::fprintf(stderr, "DispatchCompute failed: %s\n%s\n", err.c_str(), pso.msl_source.c_str());
        return 1;
    }
    ARMGT_CHECK(guest_u32[0] == stored_word);
    ARMGT_CHECK(guest_u32[1] == 0xA5000001u);
    metal.DestroyComputePipeline(pso);
    // Load the input at dispatch time so the host compiler cannot fold the comparison.
    constexpr std::uint32_t ordered_code[]{
        0xe0300000u, 0x80000000u, // buffer_load_dword v0, off, s[0:3], 0
        0xbf8c0f70u,              // s_waitcnt vmcnt(0)
        0x7c100080u,              // v_cmp_u_f32 vcc, 0, v0
        0x7e020280u,              // v_mov_b32 v1, 0
        0x00000281u,              // v_cndmask_b32 v0, 1, v1, vcc
        0xe0700000u, 0x80000000u, // buffer_store_dword v0, off, s[0:3], 0
        0xbf810000u,
    };
    ARMGT_CHECK(armgt::CompileGcnComputeToSpirv(ordered_code, std::size(ordered_code), 1, 1, 1,
                                                spirv, err, descriptor));
    ARMGT_CHECK(metal.CompileSpirvComputePipeline(spirv, pso, err));
    guest_u32[0] = 0x7fc00000u; // quiet NaN
    ARMGT_CHECK(metal.DispatchCompute(pso, {1, 1, 1}, std::span{&buffer, 1}, err));
    ARMGT_CHECK(guest_u32[0] == 0);
    guest_u32[0] = 0x3f800000u; // 1.0f
    ARMGT_CHECK(metal.DispatchCompute(pso, {1, 1, 1}, std::span{&buffer, 1}, err));
    ARMGT_CHECK(guest_u32[0] == 1);
    metal.DestroyComputePipeline(pso);
    guest_u32[0] = 0xA5000000u;

    // GCN IMAGE_SAMPLE_L with DA=1 on a Color2D T# and force_unnormalized=1 S#:
    // must skip the slice VGPR (v2) to read explicit LOD from v3, and normalize (v0, v1)
    // by the sampled mip level's dimensions rather than mip 0.
    {
        constexpr std::uint32_t hiz_sample_code[]{
            0xe0300000u, 0x80000300u, // buffer_load_dword v3, off, s[0:3], 0 (dynamic LOD)
            0xbf8c0f70u,              // s_waitcnt vmcnt(0)
            0x7e0002ffu, 0x40600000u, // v_mov_b32 v0, 3.5f (x at mip lod)
            0x7e0202ffu, 0x40200000u, // v_mov_b32 v1, 2.5f (y at mip lod)
            0x7e040280u,              // v_mov_b32 v2, 0.0f (array slice, ignored for Color2D)
            0xbe8c03ffu, 0x00008036u, // s_mov_b32 s12, 0x8036 (force_unnormalized=1)
            0xbe8d03ffu, 0x00fff000u, // s_mov_b32 s13, 0x00fff000 (min_lod=0, max_lod=15.996)
            0xbe8e03ffu, 0x05000000u, // s_mov_b32 s14, 0x05000000 (mip_filter=Point)
            0xbe8f0380u,              // s_mov_b32 s15, 0
            0xf0904100u, 0x00610000u, // image_sample_l v0, v[0:3], s[4:11], s[12:15] dmask:0x1 da
            0xbf8c0f70u,              // s_waitcnt vmcnt(0)
            0xe0700000u, 0x80000000u, // buffer_store_dword v0, off, s[0:3], 0
            0xbf810000u,              // s_endpgm
        };
        // s[0:3] = output buffer V#, s[4:11] = 512x256 10-mip R32F Linear Color2D T#
        constexpr std::uint32_t hiz_user_data[]{
            1u, 0u, 4u, 0u,
            0x70020029u, 0x1c400000u, 0x703fc1ffu, 0x96890004u,
            0x003fe000u, 0u, 0u, 0u,
        };
        std::vector<std::uint32_t> hiz_spirv;
        std::string hiz_err;
        ARMGT_CHECK(armgt::CompileGcnComputeToSpirv(hiz_sample_code, std::size(hiz_sample_code),
                                                    1, 1, 1, hiz_spirv, hiz_err, hiz_user_data));
        armgt::MetalComputePipelineHandle hiz_pso{};
        ARMGT_CHECK(metal.CompileSpirvComputePipeline(hiz_spirv, hiz_pso, hiz_err));
        const std::string& msl = hiz_pso.msl_source;
        // Must NOT hardcode level(0.0) from slice v2, must query mip count, and the outer
        // get_width/get_height calls must query the dynamic clamped LOD (not 0u).
        ARMGT_CHECK(msl.find("level(0.0)") == std::string::npos);
        ARMGT_CHECK(msl.find("get_num_mip_levels()") != std::string::npos);
        ARMGT_CHECK(msl.find(".sample(") != std::string::npos);
        ARMGT_CHECK(msl.find("get_width(min(") != std::string::npos);
        ARMGT_CHECK(msl.find("get_height(min(") != std::string::npos);
        metal.DestroyComputePipeline(hiz_pso);
    }

    // 4. Execute zero-copy Apple Silicon UMA compute shader directly on 1:1 mapped guest memory!
    constexpr std::uint32_t kXorMask = 0x5A5A1234u;
    const bool uma_ok = metal.RunZeroCopyUmaComputeTest(kGuestBase, uma_size, kXorMask, err);
    if (!uma_ok) {
        std::fprintf(stderr, "RunZeroCopyUmaComputeTest failed: %s\n", err.c_str());
    }
    ARMGT_CHECK(uma_ok);
    ARMGT_CHECK(mem_map.IsRangeGpuWritten(kGuestBase, uma_size));
    for (std::size_t i = 0; i < word_count; ++i) {
        const std::uint32_t expected = static_cast<std::uint32_t>(0xA5000000u + i) ^ kXorMask;
        ARMGT_CHECK(guest_u32[i] == expected);
    }

    // 5. Benchmark direct Metal command buffer commit+wait latency (vs MoltenVK's ~18.8 us).
    double p50_us = 0.0;
    double mean_us = 0.0;
    ARMGT_CHECK(metal.BenchmarkEmptyCommitUs(100, p50_us, mean_us, err));

    // 6. Test VideoOut guest framebuffer registration & flip directly from shared 1:1 UMA memory!
    const std::string fb_path = (temporary / "framebuffer.bin").string();
    constexpr std::uint32_t kFbW = 1280;
    constexpr std::uint32_t kFbH = 720;
    constexpr std::size_t kPaddedH = ((kFbH + armgt::kDisplayTileHeight - 1) /
                                      armgt::kDisplayTileHeight) * armgt::kDisplayTileHeight;
    constexpr std::size_t kFbBytes = kFbW * kPaddedH * 4;
    {
        int fd = ::open(fb_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        ARMGT_CHECK(fd >= 0);
        ARMGT_CHECK(::ftruncate(fd, static_cast<off_t>(kFbBytes)) == 0);
        ::close(fd);
    }
    constexpr std::uint64_t kFbGuestVaddr = 0x7202000000ull;
    ARMGT_CHECK(mem_map.MapRegion(1, kFbGuestVaddr, kFbBytes, 0, 0x3u, fb_path.c_str(), true) ==
                armgt::Status::Ok);
    auto* fb_px = mem_map.Translate(kFbGuestVaddr, kFbBytes);
    ARMGT_CHECK(fb_px != nullptr);
    // Draw a crisp color-bar + checkerboard test pattern into guest UMA memory (BGRA8).
    for (std::uint32_t y = 0; y < kFbH; ++y) {
        for (std::uint32_t x = 0; x < kFbW; ++x) {
            const std::size_t off = (static_cast<std::size_t>(y) * kFbW + x) * 4;
            const bool checker = ((x / 32) ^ (y / 32)) & 1;
            const std::uint8_t r = static_cast<std::uint8_t>((x * 255) / kFbW);
            const std::uint8_t g = static_cast<std::uint8_t>((y * 255) / kFbH);
            const std::uint8_t b = checker ? 210 : 60;
            fb_px[off + 0] = b;
            fb_px[off + 1] = g;
            fb_px[off + 2] = r;
            fb_px[off + 3] = 255;
        }
    }
    const int vo_handle = metal.VideoOutOpen();
    ARMGT_CHECK(vo_handle == 1);
    const std::uint64_t fb_addrs[1] = {kFbGuestVaddr};
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(vo_handle, 0, fb_addrs, 1, kFbW, kFbH, kFbW,
                                             0x80000000u, 1) == 0);
    for (int f = 0; f < 6; ++f) {
        metal.PumpEventsOnce();
        ARMGT_CHECK(metal.VideoOutSubmitFlip(vo_handle, 0, f, false));
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    ARMGT_CHECK(metal.CaptureFramePng(out_png));
    ARMGT_CHECK(std::filesystem::exists(out_png));
    ARMGT_CHECK(std::filesystem::file_size(out_png) > 1024);

    const auto linear_pixels = ReadCapturedPixels(out_png);
    for (std::uint32_t y = 112; y < 144; ++y) {
        for (std::uint32_t x = 144; x < 192; ++x) {
            const auto offset = (std::size_t{y} * kFbW + x) * 4;
            fb_px[offset + 3] = x < 168 ? 0 : 64;
        }
    }
    ARMGT_CHECK(metal.VideoOutSubmitFlip(vo_handle, 0, 6, false));
    ARMGT_CHECK(metal.CaptureFramePng(out_png));
    ARMGT_CHECK(ReadCapturedPixels(out_png) == linear_pixels);

    std::vector<std::uint32_t> tiled(kFbBytes / 4);
    for (std::uint32_t y = 0; y < kFbH; ++y) {
        for (std::uint32_t x = 0; x < kFbW; ++x) {
            const auto index = armgt::DisplayTiledWordOffset(x, y, kFbW);
            std::memcpy(&tiled[index], fb_px + (std::size_t{y} * kFbW + x) * 4, 4);
        }
    }
    ARMGT_CHECK(mem_map.WriteDirect(kFbGuestVaddr, tiled.data(), kFbBytes));
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(vo_handle, 1, fb_addrs, 1, kFbW, kFbH, kFbW,
                                             0x80000000u, 0) == 0);
    char tiled_png[] = "/tmp/armgt_metal_tiled_XXXXXX";
    const int capture_fd = ::mkstemp(tiled_png);
    ARMGT_CHECK(capture_fd >= 0);
    ::close(capture_fd);
    ARMGT_CHECK(metal.VideoOutSubmitFlip(vo_handle, 1, 7, false));
    ARMGT_CHECK(metal.CaptureFramePng(tiled_png));
    const auto tiled_pixels = ReadCapturedPixels(tiled_png);
    ::unlink(tiled_png);
    ARMGT_CHECK(tiled_pixels == linear_pixels);

    const auto tel = metal.GetTelemetry();
    std::printf(
        "[PASS] test_arm64_direct_metal: device='%s' uma=%d spirv->msl->pso=ok zero_copy_uma=ok "
        "empty_commit_p50=%.2f us (mean=%.2f us) frames=%llu png=%s (%llu bytes)\n",
        tel.device_name.c_str(), tel.has_unified_memory ? 1 : 0, p50_us, mean_us,
        static_cast<unsigned long long>(tel.frames_presented), out_png.c_str(),
        static_cast<unsigned long long>(std::filesystem::file_size(out_png)));

    metal.Shutdown();
    mem_map.UnmapAll();
    ::unlink(backing_path.c_str());
    ::unlink(fb_path.c_str());
    if (argc <= 2) ::unlink(out_png.c_str());
    ARMGT_CHECK(::rmdir(directory) == 0);
    return 0;
}
