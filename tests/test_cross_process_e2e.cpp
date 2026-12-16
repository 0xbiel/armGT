#include "armgt/client.hpp"
#include "armgt/pm4_parser.hpp"
#include "armgt/shm_ring.hpp"
#include "test_check.hpp"

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
std::uint32_t MakeType3(std::uint32_t opcode, std::uint32_t body_dwords) {
    return (3u << 30) | ((body_dwords - 1u) << 16) | (opcode << 8);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <path-to-armgt-daemon>\n", argv[0]);
        return 2;
    }
    const std::string daemon_bin = argv[1];

    char shm_tmpl[] = "/tmp/armgt_e2e_shm_XXXXXX";
    int shm_tmp_fd = ::mkstemp(shm_tmpl);
    ARMGT_CHECK(shm_tmp_fd >= 0);
    ::close(shm_tmp_fd);
    ::unlink(shm_tmpl);
    const std::string shm_path(shm_tmpl);

    char mem_tmpl[] = "/tmp/armgt_e2e_mem_XXXXXX";
    int mem_fd = ::mkstemp(mem_tmpl);
    ARMGT_CHECK(mem_fd >= 0);
    const std::string mem_path(mem_tmpl);

    constexpr std::uint64_t kMemSize = 1024 * 1024; // 1 MiB simulated PS4 Direct Memory
    constexpr std::uint64_t kGuestBase = 0x00000002'10000000ull;
    ARMGT_CHECK(::ftruncate(mem_fd, static_cast<off_t>(kMemSize)) == 0);
    void* guest_ram = ::mmap(nullptr, kMemSize, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, 0);
    ARMGT_CHECK(guest_ram != MAP_FAILED);

    // Spawn real armgt-daemon in a separate process.
    pid_t pid = ::fork();
    ARMGT_CHECK(pid >= 0);
    if (pid == 0) {
        ::execl(daemon_bin.c_str(), daemon_bin.c_str(),
                "--shm", shm_path.c_str(),
                "--no-vulkan",
                nullptr);
        _exit(127);
    }

    // Connect from the client process.
    armgt::Client client;
    ARMGT_CHECK(client.Connect(shm_path, 5000) == armgt::Status::Ok);
    ARMGT_CHECK(client.MapBackingRegion(0, kGuestBase, kMemSize, 0, 3, mem_path) == armgt::Status::Ok);

    // A reused virtual slot can name the same physical ring after a scene change.
    for (int generation = 0; generation < 2; ++generation) {
        ARMGT_CHECK(client.MapComputeQueue(1, 2, kGuestBase + 0x4000,
                                           kGuestBase + 0x8000, 64) == armgt::Status::Ok);
        ARMGT_CHECK(client.DingDong(3, 16) == armgt::Status::Ok);
        ARMGT_CHECK(client.UnmapComputeQueue(3) == armgt::Status::Ok);
    }

    // Build a realistic multi-draw PM4 command buffer inside shared guest memory.
    std::vector<std::uint32_t> dcb;
    for (int d = 0; d < 32; ++d) {
        dcb.push_back(MakeType3(armgt::pm4::kItSetContextReg, 2));
        dcb.push_back(0x00000020u);
        dcb.push_back(static_cast<std::uint32_t>(d));
        dcb.push_back(MakeType3(armgt::pm4::kItDrawIndexAuto, 2));
        dcb.push_back(6u);
        dcb.push_back(1u);
    }
    dcb.push_back(MakeType3(armgt::pm4::kItDispatchDirect, 4));
    dcb.push_back(16u);
    dcb.push_back(1u);
    dcb.push_back(1u);
    dcb.push_back(1u);
    dcb.push_back(MakeType3(armgt::pm4::kItReleaseMem, 6));
    for (int i = 0; i < 6; ++i) dcb.push_back(0u);

    const std::uint32_t dcb_bytes = static_cast<std::uint32_t>(dcb.size() * sizeof(std::uint32_t));
    std::memcpy(guest_ram, dcb.data(), dcb_bytes);

    // Submit 60 simulated frames (32 draws + 1 dispatch + 1 EOP per frame).
    armgt::CmdBufDesc desc{};
    desc.dcb_gpu_addr = kGuestBase;
    desc.dcb_size_bytes = dcb_bytes;

    for (int f = 0; f < 60; ++f) {
        ARMGT_CHECK(client.SubmitAndFlipCommandBuffers(&desc, 1, 1, f % 3, 1, f) == armgt::Status::Ok);
    }
    ARMGT_CHECK(client.SubmitDone() == armgt::Status::Ok);

    const auto flip = client.GetFlipStatus();
    ARMGT_CHECK(flip.status == armgt::Status::Ok);
    ARMGT_CHECK(flip.flip_count == 60);
    ARMGT_CHECK(flip.flip_arg == 59);

    // Measure cross-process GuestFaultRead RPC roundtrip latency (200 clean hits + 1 GPU-dirty).
    std::vector<std::uint64_t> clean_lat_ns;
    clean_lat_ns.reserve(200);
    for (int i = 0; i < 200; ++i) {
        const std::uint64_t t0 = armgt::MonotonicNowNs();
        const auto res = client.GuestFaultRead(kGuestBase + 0x10000, 64);
        const std::uint64_t dt = armgt::MonotonicNowNs() - t0;
        ARMGT_CHECK(res.status == armgt::Status::Ok);
        ARMGT_CHECK(!res.was_gpu_written);
        clean_lat_ns.push_back(dt);
    }

    // Mark a page GPU-written and confirm fault RPC reports dirty once, then clean.
    ARMGT_CHECK(client.ProtectGuestRegion(kGuestBase + 0x20000, armgt::kPs4PageSize, 0) == armgt::Status::Ok);
    const auto dirty_res = client.GuestFaultRead(kGuestBase + 0x20000, 64);
    ARMGT_CHECK(dirty_res.status == armgt::Status::Ok && dirty_res.was_gpu_written);
    const auto post_clean = client.GuestFaultRead(kGuestBase + 0x20000, 64);
    ARMGT_CHECK(post_clean.status == armgt::Status::Ok && !post_clean.was_gpu_written);

    armgt::TelemetrySnapshot stats{};
    ARMGT_CHECK(client.QueryStats(stats) == armgt::Status::Ok);
    ARMGT_CHECK(stats.dingdong_calls == 2);
    ARMGT_CHECK(stats.flip_calls == 60);
    ARMGT_CHECK(stats.pm4_draws == 60 * 32);
    ARMGT_CHECK(stats.pm4_dispatches == 60);
    ARMGT_CHECK(stats.pm4_eops == 60);
    ARMGT_CHECK(stats.fault_clean_hits == 201);
    ARMGT_CHECK(stats.fault_gpu_downloads == 1);
    ARMGT_CHECK(stats.active_backing_regions == 1);

    // Consecutive virtual pages often refer to descending DM offsets. Exercise
    // slot reuse across packet boundaries and a hole in the virtual range.
    constexpr auto page = armgt::kPs4PageSize;
    constexpr auto count = armgt::kMaxRegionBatch + 3;
    std::vector<armgt::RegionOpPayload> maps;
    std::vector<std::uint32_t> slots;
    for (std::uint32_t i = 0; i < count; ++i) {
        slots.push_back(1 + 2 * i);
        const auto address = kGuestBase + kMemSize + (i + (i >= 40)) * page;
        const auto offset = kMemSize - page - (i * page % kMemSize);
        maps.push_back({slots.back(), 0x12, address, page, offset});
    }
    armgt::TelemetrySnapshot updated{};
    for (int repeat = 0; repeat < 2; ++repeat) {
        ARMGT_CHECK(client.MapBackingRegions(maps, mem_path) == armgt::Status::Ok);
        ARMGT_CHECK(client.QueryStats(updated) == armgt::Status::Ok);
        ARMGT_CHECK(updated.active_backing_regions == count + 1);
        ARMGT_CHECK(client.MapBackingRegions(maps, mem_path) == armgt::Status::InvalidArg);
        ARMGT_CHECK(client.UnmapBackingRegions(slots) == armgt::Status::Ok);
        ARMGT_CHECK(client.UnmapBackingRegions(slots) == armgt::Status::Ok);
        ARMGT_CHECK(client.QueryStats(updated) == armgt::Status::Ok);
        ARMGT_CHECK(updated.active_backing_regions == 1);
    }
    // A bad backing size installs the valid prefix only. The client can
    // unmap the whole requested list to clean up after the failure.
    maps[2].file_offset = kMemSize;
    ARMGT_CHECK(client.MapBackingRegions(maps, mem_path) == armgt::Status::IoError);
    ARMGT_CHECK(client.QueryStats(updated) == armgt::Status::Ok);
    ARMGT_CHECK(updated.active_backing_regions == 3);
    ARMGT_CHECK(client.UnmapBackingRegions(slots) == armgt::Status::Ok);
    maps[1].region_slot = maps[0].region_slot;
    ARMGT_CHECK(client.MapBackingRegions(maps, mem_path) == armgt::Status::InvalidArg);
    slots.back() = armgt::kMaxBackingRegions;
    ARMGT_CHECK(client.UnmapBackingRegions(slots) == armgt::Status::InvalidArg);
    ARMGT_CHECK(client.QueryStats(updated) == armgt::Status::Ok);
    ARMGT_CHECK(updated.active_backing_regions == 1);

    // A slow renderer can reply after the caller has already timed out.
    int stopped_status = 0;
    ARMGT_CHECK(::kill(pid, SIGSTOP) == 0);
    ARMGT_CHECK(::waitpid(pid, &stopped_status, WUNTRACED) == pid && WIFSTOPPED(stopped_status));
    armgt::TelemetrySnapshot delayed{};
    const auto timed_out = client.QueryStats(delayed);
    ARMGT_CHECK(::kill(pid, SIGCONT) == 0);
    const auto recovered = client.QueryStats(delayed);
    if (recovered != armgt::Status::Ok) {
        ::kill(pid, SIGTERM);
        ::waitpid(pid, nullptr, 0);
    }
    ARMGT_CHECK(timed_out == armgt::Status::Timeout);
    ARMGT_CHECK(recovered == armgt::Status::Ok && delayed.flip_calls == 60);

    ARMGT_CHECK(client.ShutdownDaemon() == armgt::Status::Ok);
    client.Disconnect();

    int wstatus = 0;
    ARMGT_CHECK(::waitpid(pid, &wstatus, 0) == pid);
    ARMGT_CHECK(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    std::sort(clean_lat_ns.begin(), clean_lat_ns.end());
    const double p50_us = static_cast<double>(clean_lat_ns[clean_lat_ns.size() / 2]) / 1000.0;
    const double p95_us = static_cast<double>(clean_lat_ns[(clean_lat_ns.size() * 95) / 100]) / 1000.0;

    ::munmap(guest_ram, kMemSize);
    ::close(mem_fd);
    ::unlink(mem_path.c_str());
    ::unlink(shm_path.c_str());

    std::printf("[PASS] test_cross_process_e2e: 60 frames (%llu draws), fault RPC p50=%.2f us, p95=%.2f us\n",
                static_cast<unsigned long long>(stats.pm4_draws), p50_us, p95_us);
    return 0;
}
