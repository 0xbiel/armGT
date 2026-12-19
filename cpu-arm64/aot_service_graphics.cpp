// Native arm64 macOS VideoOut + GnmDriver bridge to armgt-daemon (Direct Metal).
// Reuses shadGT's exact gnmdriver.cpp and video_out.cpp PM4 builders and VideoOut logic,
// talking zero-copy over shared memory + file-backed DirectMemory to armgt-daemon.

#include "aot_equeue.hpp"
#include "aot_page_protection.hpp"
#include "aot_services.hpp"
#include "native_direct_memory.hpp"

#include "armgt/client.hpp"
#include "armgt/protocol.hpp"

#include "common/elf_info.h"
#include "common/logging/log.h"
#include "common/types.h"
#include "core/emulator_settings.h"
#include "core/libraries/gnmdriver/gnmdriver.h"
#include "core/libraries/kernel/equeue.h"
#include "core/libraries/kernel/process.h"
#include "core/libraries/kernel/time.h"
#include "core/libraries/libs.h"
#include "core/libraries/videoout/driver.h"
#include "core/libraries/videoout/video_out.h"
#include "core/libraries/videoout/videoout_error.h"
#include "core/loader/symbols_resolver.h"
#include "core/platform.h"
#include "sdl_window.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/renderer_vulkan/vk_presenter.h"

#include <execinfo.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// Global expected by gnmdriver.cpp
Frontend::WindowSDL* g_window = nullptr;

namespace Core {
class Emulator {
public:
    static void InitElfInfo() {
        auto& game_info = Common::ElfInfo::Instance();
        game_info.initialized = true;
        game_info.game_serial = "CUSA24769";
        game_info.title = "Gran Turismo 7";
        game_info.app_ver = "01.71";
        game_info.firmware_ver = 0x09000000;
        game_info.raw_firmware_ver = 0x09000000;
        game_info.sdk_ver = 0x09008000;
    }
};
}  // namespace Core

namespace armgt::aot {

namespace {

constexpr int64_t kFlipForwardEq = -2;
constexpr int64_t kVblankForwardEq = -3;
bool GuestVblankTimerEnabled();
void SignalGuestVblank(u64 ident, s64 filter);
void StartGuestVblankTimer();
// ARMGT_TRACE_FRAME_PACING: when graphics submits happen relative to flip completion and vblank.
std::atomic<std::int64_t> g_pace_last_flip_ns{0};
std::atomic<std::int64_t> g_pace_last_vblank_ns{0};
std::int64_t PaceNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool FramePacingTrace() {
    static const bool enabled = std::getenv("ARMGT_TRACE_FRAME_PACING") != nullptr;
    return enabled;
}
constexpr uint32_t kScratchBackingSlot = armgt::kVideoOutScratchSlot;
constexpr size_t kScratchRegionBytes = 16u * 1024u * 1024u;  // 16 MiB shared scratch + VO labels
constexpr size_t kTessRingOffset = 0x10000u;                 // 64 KiB..192 KiB: 128 KiB tess factor ring
constexpr size_t kScratchRingOffset = 0x40000u;              // 256 KiB..16 MiB: DCB/CCB scratch ring

armgt::Client g_client;
std::mutex g_connect_mutex;
std::atomic<bool> g_connected{false};
std::atomic<bool> g_stop_reverse{false};
std::mutex g_early_flip_mutex;
std::condition_variable g_early_flip_cv;
uint32_t g_early_flips_in_flight = 0;
std::atomic<uint64_t> g_submit_count{0};
thread_local bool g_notify_submit_idle = false;

struct TrackedBacking {
    uint32_t slot = 0;
    uint64_t guest_vaddr = 0;
    uint64_t size_bytes = 0;
    uint64_t file_offset = 0;
    uint32_t prot = 3;
    std::string posix_path;
};

std::mutex g_backing_mutex;
std::mutex g_backing_update_mutex;
// Ordinary mappings are disjoint after carving. Scratch is permanent and
// must never be split or reused when a guest range is replaced.
std::map<uint64_t, TrackedBacking> g_backings;
std::optional<TrackedBacking> g_scratch_backing;
std::array<bool, armgt::kMaxBackingRegions> g_slot_used{};
uint32_t g_first_free_slot = 0;

// Shared scratch buffer (page 0..15 = VideoOutPort + buffer_labels, +64 KiB..16 MiB = DCB/CCB ring).
std::mutex g_scratch_mutex;
uint8_t* g_scratch_base = nullptr;
size_t g_scratch_size = 0;
size_t g_scratch_cursor = kScratchRingOffset;
std::string g_scratch_path;
int g_scratch_fd = -1;
Libraries::VideoOut::VideoOutPort* g_active_vo_port = nullptr;

// Latest pad input received from armgt-daemon.
std::mutex g_pad_mutex;
armgt::PadInput g_latest_pad{};
std::optional<armgt::PadMotion> g_latest_motion;

struct GuestPageProtection {
    int prot = PROT_READ | PROT_WRITE;
    uint64_t generation = 0;
};

std::mutex g_prot_mutex;
std::unordered_map<uint64_t, GuestPageProtection> g_gpu_protected_pages;
uint64_t g_prot_generation = 0;

struct sigaction g_prev_sigbus{};
struct sigaction g_prev_sigsegv{};
std::atomic<bool> g_fault_handler_installed{false};

[[noreturn]] void FailGpuRpc(const char* operation, armgt::Status status) {
    std::fprintf(stderr, "[armgt-native-gpu] %s failed (status=%d); stopping guest\n",
                 operation, static_cast<int>(status));
    std::fflush(stderr);
    std::_Exit(1);
}

void CleanupScratchFile() {
    g_stop_reverse.store(true, std::memory_order_release);
    g_early_flip_cv.notify_all();
    if (g_scratch_fd >= 0) {
        ::close(g_scratch_fd);
        g_scratch_fd = -1;
    }
    if (!g_scratch_path.empty()) {
        ::unlink(g_scratch_path.c_str());
        g_scratch_path.clear();
    }
}

bool IsRangeBacked(uint64_t addr, uint64_t size, bool include_scratch = true) {
    if (addr == 0 || size == 0) return false;
    std::scoped_lock lk{g_backing_mutex};
    const auto contains = [&](const TrackedBacking& b) {
        return addr >= b.guest_vaddr && size <= b.size_bytes && addr - b.guest_vaddr <= b.size_bytes - size;
    };
    if (include_scratch && g_scratch_backing && contains(*g_scratch_backing)) return true;
    const auto after = g_backings.upper_bound(addr);
    return after != g_backings.begin() && contains(std::prev(after)->second);
}

bool MapTrackedBackingLocked(uint64_t address, uint64_t size, uint64_t file_offset,
                             uint32_t prot, const std::string& posix_path) {
    uint32_t slot = armgt::kMaxBackingRegions;
    {
        std::scoped_lock lk{g_backing_mutex};
        while (g_first_free_slot < kScratchBackingSlot && g_slot_used[g_first_free_slot]) ++g_first_free_slot;
        slot = g_first_free_slot;
    }
    if (slot >= kScratchBackingSlot) {
        std::fprintf(stderr, "[armgt-native-gpu] ERROR: out of backing region slots\n");
        std::fflush(stderr);
        return false;
    }
    const auto st = g_client.MapBackingRegion(slot, address, size, file_offset, prot, posix_path);
    if (st != armgt::Status::Ok) {
        std::fprintf(stderr,
                     "[armgt-native-gpu] MapBackingRegion slot=%u va=%#llx+%#llx off=%#llx (%s) failed (%d)\n",
                     slot, static_cast<unsigned long long>(address),
                     static_cast<unsigned long long>(size),
                     static_cast<unsigned long long>(file_offset), posix_path.c_str(),
                     static_cast<int>(st));
        FailGpuRpc("MapBackingRegion", st);
    }
    std::scoped_lock lk{g_backing_mutex};
    g_slot_used[slot] = true;
    g_backings.emplace(address, TrackedBacking{slot, address, size, file_offset, prot, posix_path});
    return true;
}

// Carves [address, address + size) out of all overlapping tracked backings, unmapping the
// original slots and re-mapping any surviving left/right remainders so armgt-daemon stays
// synchronized with DirectMemory::carve(). Must be called with g_backing_update_mutex held.
void CarveTrackedBackingsLocked(uint64_t address, uint64_t size) {
    const uint64_t end = address + size;
    std::vector<TrackedBacking> overlapped;
    {
        std::scoped_lock lock{g_backing_mutex};
        auto it = g_backings.lower_bound(address);
        if (it != g_backings.begin()) {
            const auto prior = std::prev(it);
            if (address - prior->first < prior->second.size_bytes) it = prior;
        }
        while (it != g_backings.end() && it->first < end) {
            overlapped.push_back(std::move(it->second));
            it = g_backings.erase(it);
        }
    }
    if (overlapped.empty()) return;
    if (overlapped.size() == 1) {
        const auto status = g_client.UnmapBackingRegion(overlapped.front().slot);
        if (status != armgt::Status::Ok && status != armgt::Status::NotMapped)
            FailGpuRpc("UnmapBackingRegion", status);
    } else {
        std::vector<uint32_t> slots;
        slots.reserve(overlapped.size());
        for (const auto& b : overlapped) slots.push_back(b.slot);
        const auto status = g_client.UnmapBackingRegions(slots);
        if (status != armgt::Status::Ok) FailGpuRpc("UnmapBackingRegions", status);
    }
    {
        std::scoped_lock lock{g_backing_mutex};
        for (const auto& b : overlapped) {
            g_slot_used[b.slot] = false;
            g_first_free_slot = std::min(g_first_free_slot, b.slot);
        }
    }
    for (const auto& b : overlapped) {
        const uint64_t b_start = b.guest_vaddr;
        const uint64_t b_end = b.guest_vaddr + b.size_bytes;
        if (b_start < address) {
            MapTrackedBackingLocked(b_start, address - b_start, b.file_offset, b.prot, b.posix_path);
        }
        if (b_end > end) {
            MapTrackedBackingLocked(end, b_end - end, b.file_offset + (end - b_start), b.prot, b.posix_path);
        }
    }
}

void RegisterBackingWithDaemon(uint64_t address, uint64_t size, uint64_t file_offset,
                               uint32_t prot, const std::string& posix_path) {
    if (address == 0 || size == 0 || posix_path.empty()) return;
    if (!g_connected.load(std::memory_order_acquire)) return;

    std::scoped_lock update_lock{g_backing_update_mutex};
    CarveTrackedBackingsLocked(address, size);
    MapTrackedBackingLocked(address, size, file_offset, prot, posix_path);
}

void RegisterPagesWithDaemon(uint64_t address, uint64_t stride, unsigned prot,
                             std::span<const uint64_t> offsets, const std::string& path) {
    if (offsets.empty() || !g_connected.load(std::memory_order_acquire)) return;
    std::scoped_lock update_lock{g_backing_update_mutex};
    CarveTrackedBackingsLocked(address, stride * offsets.size());

    // The update lock serializes slot assignment. Keep the lookup lock free
    // during the RPC so page-fault handlers can still inspect other backings.
    std::vector<armgt::RegionOpPayload> maps;
    maps.reserve(offsets.size());
    {
        std::scoped_lock lock{g_backing_mutex};
        auto slot = g_first_free_slot;
        for (const auto offset : offsets) {
            while (slot < kScratchBackingSlot && g_slot_used[slot]) ++slot;
            if (slot >= kScratchBackingSlot) break;
            maps.push_back({slot++, prot, address + maps.size() * stride, stride, offset});
        }
    }
    if (maps.size() != offsets.size()) {
        FailGpuRpc("MapBackingRegions: no free slots", armgt::Status::InvalidArg);
    }
    const auto status = g_client.MapBackingRegions(maps, path);
    if (status != armgt::Status::Ok) FailGpuRpc("MapBackingRegions", status);
    std::scoped_lock lock{g_backing_mutex};
    for (const auto& m : maps) {
        g_slot_used[m.region_slot] = true;
        g_backings.emplace(m.guest_vaddr, TrackedBacking{m.region_slot, m.guest_vaddr, stride,
                                                        m.file_offset, prot, path});
    }
    g_first_free_slot = maps.back().region_slot + 1;
}

void UnregisterBackingFromDaemon(uint64_t address, uint64_t size) {
    if (address == 0 || size == 0 || !g_connected.load(std::memory_order_acquire)) return;
    std::scoped_lock update_lock{g_backing_update_mutex};
    CarveTrackedBackingsLocked(address, size);
    {
        std::scoped_lock lk{g_prot_mutex};
        const uint64_t first = address & ~armgt::kPs4PageMask;
        const uint64_t end = (address + size + armgt::kPs4PageMask) & ~armgt::kPs4PageMask;
        for (uint64_t p = first; p < end; p += armgt::kPs4PageSize) {
            g_gpu_protected_pages.erase(p);
        }
    }
}

int PosixProtFromPerms(uint32_t perms) {
    const bool r = (perms & 1u) != 0;
    const bool w = (perms & 2u) != 0;
    if (w) return PROT_READ | PROT_WRITE;
    if (r) return PROT_READ;
    return PROT_NONE;
}

void RecordGuestPageProtectionLocked(uint64_t page, int prot) {
    auto tracked = g_gpu_protected_pages.find(page);
    if (tracked == g_gpu_protected_pages.end()) {
        if (prot == PROT_NONE || prot == PROT_READ) {
            g_gpu_protected_pages.emplace(page, GuestPageProtection{prot, ++g_prot_generation});
        }
    } else if (tracked->second.prot != prot) {
        tracked->second = {prot, ++g_prot_generation};
    }
}

bool SetGuestPageProtectionLocked(uint64_t address, size_t size, int prot) {
    if (::mprotect(reinterpret_cast<void*>(address), size, prot) != 0) {
        return false;
    }
    RecordGuestPageProtectionLocked(address & ~armgt::kPs4PageMask, prot);
    return true;
}

void ApplyGuestProtect(uint64_t vaddr, uint64_t size, uint32_t perms) {
    const int prot = PosixProtFromPerms(perms);
    // Keep mappings stable while changing permissions. Fault handlers see the
    // tracked permissions for a whole run before they can retry an access.
    std::scoped_lock lock{g_backing_mutex, g_prot_mutex};
    armgt::aot::ProtectBackedPages<armgt::kPs4PageSize>(
        g_backings, vaddr, size,
        [prot](uint64_t page, uint64_t length) {
            return ::mprotect(reinterpret_cast<void*>(page), length, prot) == 0;
        },
        [prot](uint64_t page) { RecordGuestPageProtectionLocked(page, prot); });
}

void ApplyGuestWriteBack(uint64_t vaddr, const uint8_t* bytes, uint32_t size) {
    if (vaddr == 0 || !bytes || size == 0) return;
    const uint64_t page = vaddr & ~armgt::kPs4PageMask;
    const size_t span = ((vaddr + size + armgt::kPs4PageMask) & ~armgt::kPs4PageMask) - page;
    std::scoped_lock lock{g_prot_mutex};
    auto it = g_gpu_protected_pages.find(page);
    const bool was_protected = (it != g_gpu_protected_pages.end() && it->second.prot != (PROT_READ | PROT_WRITE));
    if (was_protected) {
        ::mprotect(reinterpret_cast<void*>(page), span, PROT_READ | PROT_WRITE);
    }
    std::memcpy(reinterpret_cast<void*>(vaddr), bytes, size);
    if (was_protected) {
        ::mprotect(reinterpret_cast<void*>(page), span, it->second.prot);
    }
}

void GpuFaultSignalHandler(int sig, siginfo_t* info, void* uctx) {
    if (info && g_connected.load(std::memory_order_acquire)) {
        const uint64_t fault_addr = reinterpret_cast<uint64_t>(info->si_addr);
        const uint64_t page_addr = fault_addr & ~armgt::kPs4PageMask;
        bool is_write = false;
        if (auto* uc = static_cast<ucontext_t*>(uctx)) {
            const uint32_t esr = uc->uc_mcontext->__es.__esr;
            is_write = (esr & (1u << 6)) != 0;
        }

        std::optional<GuestPageProtection> tracked;
        {
            std::scoped_lock lk{g_prot_mutex};
            if (auto it = g_gpu_protected_pages.find(page_addr); it != g_gpu_protected_pages.end()) {
                tracked = it->second;
            }
        }

        const bool allowed = tracked &&
            ((tracked->prot & PROT_WRITE) != 0 || (!is_write && (tracked->prot & PROT_READ) != 0));
        if (allowed) {
            // Another thread already lifted protection while this fault was in flight.
            return;
        }
        if (tracked) {
            const auto fault = is_write
                ? g_client.GuestFaultWrite(page_addr, armgt::kPs4PageSize)
                : g_client.GuestFaultRead(page_addr, armgt::kPs4PageSize);
            if (fault.status != armgt::Status::Ok) {
                FailGpuRpc(is_write ? "GuestFaultWrite" : "GuestFaultRead", fault.status);
            }
            const int desired = is_write ? (PROT_READ | PROT_WRITE) : PROT_READ;
            std::scoped_lock lk{g_prot_mutex};
            auto it = g_gpu_protected_pages.find(page_addr);
            if (it == g_gpu_protected_pages.end() ||
                (it->second.prot == PROT_NONE || (is_write && it->second.prot == PROT_READ))) {
                SetGuestPageProtectionLocked(page_addr, armgt::kPs4PageSize, desired);
            }
            return;
        }
    }

    // Not a GPU-tracked page fault: log faulting address & backtrace & re-raise.
    {
        char buf[192];
        const uint64_t addr = info ? reinterpret_cast<uint64_t>(info->si_addr) : 0;
        uint64_t pc = 0;
        uint32_t esr = 0;
        if (auto* uc = static_cast<ucontext_t*>(uctx)) {
            pc = uc->uc_mcontext->__ss.__pc;
            esr = uc->uc_mcontext->__es.__esr;
        }
        int n = std::snprintf(buf, sizeof(buf),
                              "[armgt-native-gpu] Unhandled signal %d addr=%#llx host_pc=%#llx esr=%#x guest_pc=%#llx guest_sp=%#llx\n",
                              sig, static_cast<unsigned long long>(addr),
                              static_cast<unsigned long long>(pc), esr,
                              static_cast<unsigned long long>(current_guest_pc()),
                              static_cast<unsigned long long>(current_guest_sp()));
        if (n > 0) (void)::write(2, buf, static_cast<size_t>(n));
        void* frames[24];
        int nframes = ::backtrace(frames, 24);
        ::backtrace_symbols_fd(frames, nframes, 2);
    }
    struct sigaction* prev = (sig == SIGBUS) ? &g_prev_sigbus : &g_prev_sigsegv;
    sigaction(sig, prev, nullptr);
    raise(sig);
}

void InstallGpuFaultHandler() {
    if (g_fault_handler_installed.exchange(true)) return;
    struct sigaction sa{};
    sa.sa_sigaction = GpuFaultSignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGBUS, &sa, &g_prev_sigbus);
    sigaction(SIGSEGV, &sa, &g_prev_sigsegv);
}

u64* FindVideoOutLabel(std::uintptr_t address) {
    auto* port = g_active_vo_port;
    if (!port) return nullptr;
    const auto base = reinterpret_cast<std::uintptr_t>(port->buffer_labels.data());
    const auto offset = address - base;
    if (offset >= sizeof(port->buffer_labels) || offset % sizeof(u64) != 0) return nullptr;
    return &port->buffer_labels[offset / sizeof(u64)];
}

bool EarlySubmitFlipEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ARMGT_EARLY_SUBMIT_FLIP");
        return !env || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

void CompleteVideoOutFlip(Libraries::VideoOut::VideoOutPort& port, s32 buffer_index,
                          s64 flip_arg, bool is_eop, u64 ident, int16_t filter, u64 udata) {
    if (FramePacingTrace()) g_pace_last_flip_ns.store(PaceNowNs(), std::memory_order_relaxed);
    {
        std::scoped_lock lk{port.port_mutex};
        auto& status = port.flip_status;
        ++status.count;
        status.process_time = active_process_time_us();
        status.tsc = active_read_tsc();
        status.flip_arg = flip_arg;
        status.current_buffer = buffer_index;
        if (is_eop && status.gc_queue_num > 0) --status.gc_queue_num;
        if (status.flip_pending_num > 0) --status.flip_pending_num;
    }
    if (port.prev_index >= 0 && port.prev_index < static_cast<s32>(port.buffer_labels.size())) {
        std::atomic_ref<u64>{port.buffer_labels[port.prev_index]}.store(0, std::memory_order_release);
        port.SignalVoLabel();
    }
    port.prev_index = buffer_index;
    std::vector<Libraries::Kernel::OrbisKernelEqueue> eqs;
    {
        std::scoped_lock lk{port.vo_mutex};
        eqs = port.flip_events;
    }
    for (auto eq : eqs) {
        equeue_trigger_event(eq, ident, filter, reinterpret_cast<void*>(udata));
    }
}

void ProcessOneReversePacket(const armgt::ReversePacket& pkt) {
    switch (pkt.opcode) {
    case armgt::ReverseOpcode::GuestPadInput: {
        std::scoped_lock lk{g_pad_mutex};
        g_latest_pad = pkt.payload.pad;
        break;
    }
    case armgt::ReverseOpcode::GuestPadMotion: {
        std::scoped_lock lk{g_pad_mutex};
        g_latest_motion = pkt.payload.motion;
        break;
    }
    case armgt::ReverseOpcode::GuestProtect: {
        ApplyGuestProtect(pkt.payload.protect.guest_vaddr, pkt.payload.protect.size_bytes,
                          pkt.payload.protect.perms);
        g_client.AckProtectSeq(pkt.seq);
        break;
    }
    case armgt::ReverseOpcode::GuestWriteBack: {
        const auto& write = pkt.payload.writeback;
        if (pkt.flags == armgt::kReverseVideoOutLabelLock) {
            uint32_t value = 0;
            if (write.size_bytes == sizeof(value)) {
                std::memcpy(&value, write.bytes, sizeof(value));
            }
            if (auto* label = FindVideoOutLabel(write.guest_vaddr); label && value == 1) {
                std::atomic_ref<u64>{*label}.store(value, std::memory_order_release);
            }
        } else {
            ApplyGuestWriteBack(write.guest_vaddr, write.bytes, write.size_bytes);
        }
        break;
    }
    case armgt::ReverseOpcode::VideoOutFlipCompleted: {
        const auto& flip = pkt.payload.video_flip;
        if (flip.handle == 1 && !flip.is_eop && flip.buffer_index >= 0) {
            std::unique_lock elk{g_early_flip_mutex};
            if (g_early_flips_in_flight > 0) {
                --g_early_flips_in_flight;
                elk.unlock();
                g_early_flip_cv.notify_all();
                break;
            }
        }
        auto* port = g_active_vo_port;
        if (port && flip.handle == 1 && flip.buffer_index >= -1 &&
            flip.buffer_index < static_cast<s32>(port->buffer_labels.size())) {
            constexpr auto ident =
                static_cast<u64>(Libraries::VideoOut::OrbisVideoOutInternalEventId::Flip);
            constexpr auto filter = armgt::aot::EventFilter::VideoOut;
            const auto udata = (static_cast<u64>(flip.flip_arg) << 16) | ident;
            CompleteVideoOutFlip(*port, flip.buffer_index, flip.flip_arg, flip.is_eop != 0,
                                 ident, filter, udata);
        }
        break;
    }
    case armgt::ReverseOpcode::VideoOutFlipRejected: {
        const auto& flip = pkt.payload.video_flip;
        if (flip.handle == 1 && !flip.is_eop && flip.buffer_index >= 0) {
            std::unique_lock elk{g_early_flip_mutex};
            if (g_early_flips_in_flight > 0) {
                --g_early_flips_in_flight;
                elk.unlock();
                g_early_flip_cv.notify_all();
                std::fprintf(stderr, "[armgt-native-gpu] VideoOut flip rejected (early, buffer=%d arg=%lld status=%d)\n",
                             flip.buffer_index, static_cast<long long>(flip.flip_arg),
                             static_cast<int32_t>(pkt.flags));
                break;
            }
        }
        auto* port = g_active_vo_port;
        if (port && flip.handle == 1 && !flip.is_eop) {
            std::scoped_lock lk{port->port_mutex};
            if (port->flip_status.flip_pending_num > 0) --port->flip_status.flip_pending_num;
            std::fprintf(stderr, "[armgt-native-gpu] VideoOut flip rejected (buffer=%d arg=%lld status=%d)\n",
                         flip.buffer_index, static_cast<long long>(flip.flip_arg),
                         static_cast<int32_t>(pkt.flags));
        }
        break;
    }
    case armgt::ReverseOpcode::GuestEqueueTrigger: {
        const auto& ev = pkt.payload.equeue;
        if (ev.eq_handle == armgt::kGpuIrqForwardEqueue) {
            const auto irq = static_cast<Platform::InterruptId>(ev.ident);
            if (irq == Platform::InterruptId::GfxFlip && ev.data != 0) {
                auto* label = FindVideoOutLabel(static_cast<std::uintptr_t>(ev.data));
                if (!label || std::atomic_ref<u64>{*label}.load(std::memory_order_acquire) != 1) {
                    std::fprintf(stderr, "[armgt-native-gpu] GPU flip arrived without its VideoOut lock label\n");
                    break;
                }
            }
            Platform::IrqC::Instance()->Signal(irq);
        } else if (ev.eq_handle == kFlipForwardEq) {
            if (auto* port = g_active_vo_port) {
                CompleteVideoOutFlip(*port, port->shared_flip_hdr.current_buffer,
                                     static_cast<s64>(ev.udata) >> 16, true,
                                     ev.ident, ev.filter, ev.udata);
            }
        } else if (ev.eq_handle == kVblankForwardEq) {
            // With the guest-side 60 Hz timer active the daemon's vblanks are redundant.
            if (!GuestVblankTimerEnabled()) SignalGuestVblank(ev.ident, ev.filter);
        } else {
            equeue_trigger_event(ev.eq_handle, ev.ident, ev.filter, reinterpret_cast<void*>(ev.udata));
        }
        break;
    }
    case armgt::ReverseOpcode::GuestEqueueAdd: {
        const auto& ev = pkt.payload.equeue;
        equeue_add_event(ev.eq_handle, ev.ident, ev.filter, ev.ev_flags, ev.fflags,
                         static_cast<uint64_t>(ev.data), reinterpret_cast<void*>(ev.udata));
        break;
    }
    case armgt::ReverseOpcode::GuestEqueueRemove: {
        const auto& ev = pkt.payload.equeue;
        equeue_remove_event(ev.eq_handle, ev.ident, ev.filter);
        break;
    }
    default:
        break;
    }
}

// A PS4 raises VideoOut vblank at a fixed 60 Hz from the display controller, independent of the
// GPU. Games pace simulation and frame timing on it (vblank events and status count). Forwarding
// vblanks from the renderer tied them to its frame loop: a 60 ms frame dropped three of four
// vblanks, so the game ran in slow motion at the render frame rate. Generate them here instead.
bool GuestVblankTimerEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ARMGT_GUEST_VBLANK");
        return !env || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

void SignalGuestVblank(u64 ident, s64 filter) {
    auto* port = g_active_vo_port;
    if (!port) return;
    if (FramePacingTrace()) g_pace_last_vblank_ns.store(PaceNowNs(), std::memory_order_relaxed);
    std::vector<Libraries::Kernel::OrbisKernelEqueue> eqs;
    u64 vcount = 0;
    {
        std::scoped_lock lk{port->vo_mutex};
        port->vblank_status.count++;
        vcount = port->vblank_status.count;
        port->vblank_status.process_time = active_process_time_us();
        port->vblank_status.tsc = active_read_tsc();
        eqs = port->vblank_events;
        port->vblank_cv.notify_all();
    }
    for (auto eq : eqs) {
        equeue_trigger_event(eq, ident, filter, reinterpret_cast<void*>((ident & 0xFFull) | (vcount << 16)));
    }
}

void GuestVblankThread() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    constexpr auto period = std::chrono::nanoseconds(16'666'667);
    constexpr u64 kVblankIdent = 0x7;   // OrbisVideoOutInternalEventId::Vblank
    constexpr s64 kVideoOutFilter = -13; // OrbisKernelEvent::Filter::VideoOut
    auto next = std::chrono::steady_clock::now() + period;
    for (;;) {
        std::this_thread::sleep_until(next);
        const auto now = std::chrono::steady_clock::now();
        // Catch up a briefly late tick one vblank at a time so the count tracks wall time; after a
        // long stall (debugger, suspend) resynchronize instead of bursting.
        if (now - next > std::chrono::milliseconds(500)) next = now;
        while (next <= now) {
            if (g_active_vo_port && g_active_vo_port->is_open) SignalGuestVblank(kVblankIdent, kVideoOutFilter);
            next += period;
        }
    }
}

void StartGuestVblankTimer() {
    static std::once_flag once;
    if (!GuestVblankTimerEnabled()) return;
    std::call_once(once, [] {
        std::thread(GuestVblankThread).detach();
        std::fprintf(stderr, "[armgt-native-gpu] Guest 60 Hz VideoOut vblank timer started\n");
    });
}

void ReverseLoopThread() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    uint32_t spins = 0;
    while (!g_stop_reverse.load(std::memory_order_relaxed)) {
        armgt::ReversePacket pkt{};
        if (g_client.PollReversePacket(pkt)) {
            ProcessOneReversePacket(pkt);
            while (g_client.PollReversePacket(pkt)) {
                ProcessOneReversePacket(pkt);
            }
            spins = 0;
        } else {
            ++spins;
            if (spins < 64) {
                asm volatile("yield");
            } else {
                g_client.WaitReversePacket(2000);
                spins = 0;
            }
        }
    }
}

std::atomic<bool> g_backings_hooked{false};

void AttachRuntimeBackings() {
    if (!g_connected.load(std::memory_order_acquire)) return;
    if (!active_direct_memory()) return;
    if (g_backings_hooked.exchange(true)) return;
    for (const auto& seg : active_segment_backings()) {
        RegisterBackingWithDaemon(seg.guest_vaddr, seg.size_bytes, seg.file_offset,
                                  seg.prot_flags, seg.posix_path);
    }
    if (auto* dmem = active_direct_memory()) {
        dmem->set_observers(
            [](DirectMemory::Address addr, DirectMemory::Address len, DirectMemory::Address off,
               unsigned prot, const std::string& path) {
                RegisterBackingWithDaemon(addr, len, off, prot, path);
            },
            [](DirectMemory::Address addr, DirectMemory::Address len) {
                UnregisterBackingFromDaemon(addr, len);
            }, RegisterPagesWithDaemon);
    }
    std::fprintf(stderr, "[armgt-native-gpu] Attached DirectMemory + %zu ELF segment backings\n",
                 active_segment_backings().size());
    std::fflush(stderr);
}

bool EnsureClientConnected() {
    if (g_connected.load(std::memory_order_acquire)) {
        AttachRuntimeBackings();
        return true;
    }
    std::scoped_lock lk{g_connect_mutex};
    if (g_connected.load(std::memory_order_acquire)) {
        AttachRuntimeBackings();
        return true;
    }

    const char* env_path = std::getenv("ARMGT_SHM_PATH");
    if (!env_path || !*env_path) {
        std::fprintf(stderr, "[armgt-native-gpu] ARMGT_SHM_PATH not set; cannot connect to armgt-daemon\n");
        std::fflush(stderr);
        return false;
    }
    const auto st = g_client.Connect(env_path, 15000);
    if (st != armgt::Status::Ok) {
        std::fprintf(stderr, "[armgt-native-gpu] ERROR: failed to connect to daemon at %s (status=%d)\n",
                     env_path, static_cast<int>(st));
        std::fflush(stderr);
        return false;
    }
    std::fprintf(stderr, "[armgt-native-gpu] Connected to native arm64 armgt-daemon at %s\n", env_path);
    std::fflush(stderr);
    InstallGpuFaultHandler();
    g_connected.store(true, std::memory_order_release);
    AttachRuntimeBackings();

    std::thread(ReverseLoopThread).detach();
    StartGuestVblankTimer();
    return true;
}

bool EnsureScratchRegion() {
    std::scoped_lock lk{g_scratch_mutex};
    if (g_scratch_base != nullptr) return true;
    if (!EnsureClientConnected()) return false;

    const char* tmp = std::getenv("TMPDIR");
    std::string path = (std::filesystem::path(tmp ? tmp : "/tmp") / "armgt-scratch-XXXXXX").string();
    int fd = ::mkstemp(path.data());
    if (fd < 0) return false;
    if (::ftruncate(fd, static_cast<off_t>(kScratchRegionBytes)) != 0) {
        ::close(fd);
        ::unlink(path.c_str());
        return false;
    }
    void* va = ::mmap(nullptr, kScratchRegionBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (va == MAP_FAILED) {
        ::close(fd);
        ::unlink(path.c_str());
        return false;
    }
    const auto st = g_client.MapBackingRegion(kScratchBackingSlot, reinterpret_cast<uint64_t>(va),
                                              kScratchRegionBytes, 0, 3u, path);
    if (st != armgt::Status::Ok) {
        ::munmap(va, kScratchRegionBytes);
        ::close(fd);
        ::unlink(path.c_str());
        FailGpuRpc("MapBackingRegion(scratch)", st);
    }
    g_scratch_base = static_cast<uint8_t*>(va);
    g_scratch_size = kScratchRegionBytes;
    g_scratch_cursor = kScratchRingOffset;
    g_scratch_path = path;
    g_scratch_fd = fd;
    std::atexit(CleanupScratchFile);
    {
        std::scoped_lock blk{g_backing_mutex};
        g_slot_used[kScratchBackingSlot] = true;
        g_scratch_backing = TrackedBacking{kScratchBackingSlot, reinterpret_cast<uint64_t>(va),
                                           kScratchRegionBytes, 0, 3u, path};
    }
    std::fprintf(stderr, "[armgt-native-gpu] Shared 1:1 scratch+VO-label region mapped at %p (%s)\n",
                 va, path.c_str());
    std::fflush(stderr);
    return true;
}

uint64_t EnsureGpuReadable(const void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return 0;
    const auto addr = reinterpret_cast<uint64_t>(ptr);
    if (IsRangeBacked(addr, bytes)) return addr;
    if (!EnsureScratchRegion()) return addr;
    std::scoped_lock lk{g_scratch_mutex};
    const size_t aligned = (bytes + 63u) & ~size_t(63u);
    if (g_scratch_cursor + aligned > g_scratch_size) {
        g_scratch_cursor = kScratchRingOffset;
    }
    uint8_t* dst = g_scratch_base + g_scratch_cursor;
    std::memcpy(dst, ptr, bytes);
    g_scratch_cursor += aligned;
    return reinterpret_cast<uint64_t>(dst);
}

// --- Static registration of ALL shadGT VideoOut + GnmDriver NIDs ---
const bool g_graphics_registered = [] {
    static Frontend::WindowSDL dummy_window;
    g_window = &dummy_window;

    Core::Emulator::InitElfInfo();

    Core::Loader::SymbolsResolver resolver;
    Libraries::GnmDriver::RegisterLib(&resolver);
    Libraries::VideoOut::RegisterLib(&resolver);
    return true;
}();

}  // namespace

VAddr tessellation_ring_base_addr() {
    if (EnsureScratchRegion() && g_scratch_base != nullptr) {
        return reinterpret_cast<VAddr>(g_scratch_base + kTessRingOffset);
    }
    alignas(0x4000) static uint8_t fallback[0x20000]{};
    return reinterpret_cast<VAddr>(fallback);
}

void notify_runtime_ready() {
    if (g_connected.load(std::memory_order_acquire)) {
        AttachRuntimeBackings();
    }
}

armgt::PadInput latest_pad_input() {
    std::scoped_lock lk{g_pad_mutex};
    return g_latest_pad;
}

std::optional<armgt::PadMotion> latest_pad_motion() {
    std::scoped_lock lk{g_pad_mutex};
    return g_latest_motion;
}

void set_pad_vibration(uint8_t large_motor, uint8_t small_motor) {
    g_client.SetPadVibration(large_motor, small_motor);
}

void set_pad_light_bar(std::optional<std::array<uint8_t, 3>> rgb) {
    if (rgb) g_client.SetPadLightBar((*rgb)[0], (*rgb)[1], (*rgb)[2]);
    else g_client.ResetPadLightBar();
}

void reset_pad_orientation() {
    g_client.ResetPadOrientation();
}

}  // namespace armgt::aot

// --- Common:: memory & assertion hooks required by shadGT headers ---
namespace Common {
void CommitMemoryPages(void* addr, std::size_t size) noexcept {
    if (addr && size) ::mprotect(addr, size, PROT_READ | PROT_WRITE);
}
void ReleaseMemoryPages(void* addr, std::size_t size) noexcept {
    if (addr && size) ::madvise(addr, size, MADV_DONTNEED);
}
}  // namespace Common

void report_fatal_assertion(const char* file, int line, const char* func, fmt::string_view fmt_str,
                            fmt::format_args args) noexcept {
    auto msg = fmt::vformat(fmt_str, args);
    std::fprintf(stderr, "[armgt-native-gpu][FATAL][%s:%d %s] %s\n", file, line, func, msg.c_str());
    std::fflush(stderr);
}
void assert_fail_impl() {
    std::fprintf(stderr, "[armgt-native-gpu][FATAL] assert_fail_impl()\n");
    std::fflush(stderr);
}
void unreachable_impl() {
    std::fprintf(stderr, "[armgt-native-gpu][FATAL] unreachable_impl()\n");
    std::fflush(stderr);
    std::abort();
}

// --- AmdGpu::Liverpool implementation talking to armgt-daemon ---
namespace AmdGpu {

Liverpool::Liverpool() = default;
Liverpool::~Liverpool() = default;

void Liverpool::SubmitGfx(std::span<const u32> dcb, std::span<const u32> ccb) {
#ifdef __APPLE__
    thread_local bool s_submit_qos_set = false;
    if (!s_submit_qos_set) {
        s_submit_qos_set = true;
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
#endif
    if (!armgt::aot::EnsureClientConnected()) return;
    armgt::CmdBufDesc desc{};
    if (!dcb.empty()) {
        desc.dcb_gpu_addr = armgt::aot::EnsureGpuReadable(dcb.data(), dcb.size_bytes());
        desc.dcb_size_bytes = static_cast<uint32_t>(dcb.size_bytes());
    }
    if (!ccb.empty()) {
        desc.ccb_gpu_addr = armgt::aot::EnsureGpuReadable(ccb.data(), ccb.size_bytes());
        desc.ccb_size_bytes = static_cast<uint32_t>(ccb.size_bytes());
    }
    if (armgt::aot::FramePacingTrace()) {
        static std::vector<double> since_flip, since_vblank;
        static std::int64_t last_flip_seen = 0;
        const auto now = armgt::aot::PaceNowNs();
        const auto flip = armgt::aot::g_pace_last_flip_ns.load(std::memory_order_relaxed);
        const auto vblank = armgt::aot::g_pace_last_vblank_ns.load(std::memory_order_relaxed);
        if (flip && flip != last_flip_seen) {  // First submit after each flip completion.
            last_flip_seen = flip;
            since_flip.push_back((now - flip) / 1e6);
            if (vblank) since_vblank.push_back((now - vblank) / 1e6);
        }
        if (since_flip.size() >= 120) {
            const auto summarize = [](std::vector<double>& v, const char* name) {
                std::sort(v.begin(), v.end());
                std::fprintf(stderr, "%s p10=%.1f p50=%.1f p90=%.1f ms", name, v[v.size() / 10], v[v.size() / 2],
                             v[v.size() * 9 / 10]);
                v.clear();
            };
            std::fprintf(stderr, "[armgt-pacing] first submit after flip: ");
            summarize(since_flip, "since_flip");
            std::fprintf(stderr, " | ");
            if (!since_vblank.empty()) summarize(since_vblank, "since_vblank");
            std::fprintf(stderr, "\n");
        }
    }
    const auto status = armgt::aot::g_client.SubmitCommandBuffers(&desc, 1);
    if (status != armgt::Status::Ok) armgt::aot::FailGpuRpc("SubmitGfx", status);
    armgt::aot::g_submit_count.fetch_add(1, std::memory_order_relaxed);
}

Common::SlotId Liverpool::AscQueues::Insert(VAddr ring, u32* read, u32 size, u32 pipe) {
    const auto slot = slots.Insert(ring, read, size, pipe);
    if (armgt::aot::EnsureClientConnected()) {
        const auto status = armgt::aot::g_client.MapComputeQueue(
            pipe, slot.index, ring, reinterpret_cast<uint64_t>(read), size);
        if (status != armgt::Status::Ok) armgt::aot::FailGpuRpc("MapComputeQueue", status);
    }
    return slot;
}

void Liverpool::AscQueues::Erase(Common::SlotId slot) {
    if (armgt::aot::g_connected.load(std::memory_order_acquire)) {
        const auto status = armgt::aot::g_client.UnmapComputeQueue(slot.index + 1);
        if (status != armgt::Status::Ok) armgt::aot::FailGpuRpc("UnmapComputeQueue", status);
    }
    slots.Erase(slot);
}

void Liverpool::SubmitAsc(u32 gnm_vqid, std::span<const u32> acb) {
    if (acb.empty() || gnm_vqid == 0) return;
#ifdef __APPLE__
    // GT7's job thread that rings the compute doorbells (Job#0) also builds the frame:
    // keep it ahead of the job workers like the graphics submitter.
    thread_local bool s_asc_qos_set = false;
    if (!s_asc_qos_set) {
        s_asc_qos_set = true;
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
#endif
    if (!armgt::aot::EnsureClientConnected()) return;
    const uint64_t addr = armgt::aot::EnsureGpuReadable(acb.data(), acb.size_bytes());
    const auto status = armgt::aot::g_client.SubmitAsc(gnm_vqid, addr, static_cast<uint32_t>(acb.size()));
    if (status != armgt::Status::Ok) armgt::aot::FailGpuRpc("SubmitAsc", status);
    armgt::aot::g_submit_count.fetch_add(1, std::memory_order_relaxed);
}

void Liverpool::SubmitDone() noexcept {
    if (!armgt::aot::EnsureClientConnected()) return;
    static const int s_async_depth = [] {
        const char* env = std::getenv("ARMGT_ASYNC_SUBMIT_DONE");
        if (!env) return 1;
        return std::atoi(env);
    }();
    if (s_async_depth > 0) {
        const auto status = armgt::aot::g_client.SubmitDonePipelined(static_cast<uint32_t>(s_async_depth));
        if (status != armgt::Status::Ok) armgt::aot::FailGpuRpc("SubmitDone", status);
        return;
    }
    // GnmDriver arms its submission lock between IsGpuIdle and SubmitDone. Request
    // the interrupt here so even work that finished between the two cannot lose a wakeup.
    const auto status = armgt::aot::g_client.SubmitDone(armgt::aot::g_notify_submit_idle);
    armgt::aot::g_notify_submit_idle = false;
    if (status != armgt::Status::Ok) armgt::aot::FailGpuRpc("SubmitDone", status);
}

bool Liverpool::IsGpuIdle() const noexcept {
    if (!armgt::aot::EnsureClientConnected()) return true;
    static const int s_async_depth = [] {
        const char* env = std::getenv("ARMGT_ASYNC_SUBMIT_DONE");
        if (!env) return 1;
        return std::atoi(env);
    }();
    if (s_async_depth > 0) return true;
    bool idle = false;
    const auto status = armgt::aot::g_client.QuerySubmissionIdle(idle);
    if (status != armgt::Status::Ok) armgt::aot::FailGpuRpc("QuerySubmissionIdle", status);
    armgt::aot::g_notify_submit_idle = !idle;
    return idle;
}

}  // namespace AmdGpu

// --- Libraries::VideoOut::VideoOutDriver talking to armgt-daemon ---
namespace Libraries::VideoOut {

VideoOutDriver::VideoOutDriver(u32 width, u32 height) {
    if (armgt::aot::EnsureScratchRegion() && armgt::aot::g_scratch_base != nullptr) {
        main_port_ = new (armgt::aot::g_scratch_base) VideoOutPort();
        port_in_shared_scratch_ = true;
    } else {
        main_port_ = new VideoOutPort();
        port_in_shared_scratch_ = false;
    }
    main_port_->resolution.full_width = width;
    main_port_->resolution.full_height = height;
    main_port_->resolution.pane_width = width;
    main_port_->resolution.pane_height = height;
    for (auto& slot : main_port_->buffer_slots) {
        slot.group_index = -1;
    }
    armgt::aot::g_active_vo_port = main_port_;
}

VideoOutDriver::~VideoOutDriver() {
    armgt::aot::g_active_vo_port = nullptr;
    if (main_port_) {
        if (port_in_shared_scratch_) {
            main_port_->~VideoOutPort();
        } else {
            delete main_port_;
        }
        main_port_ = nullptr;
    }
}

int VideoOutDriver::Open(const ServiceThreadParams*) {
    if (main_port_->is_open) return ORBIS_VIDEO_OUT_ERROR_RESOURCE_BUSY;
    if (!armgt::aot::EnsureClientConnected()) return ORBIS_VIDEO_OUT_ERROR_RESOURCE_BUSY;
    if (!port_in_shared_scratch_ && armgt::aot::EnsureScratchRegion() && armgt::aot::g_scratch_base) {
        // Move port into shared scratch if constructed before ARMGT_SHM_PATH was connected.
        auto res = main_port_->resolution;
        delete main_port_;
        main_port_ = new (armgt::aot::g_scratch_base) VideoOutPort();
        main_port_->resolution = res;
        for (auto& slot : main_port_->buffer_slots) slot.group_index = -1;
        port_in_shared_scratch_ = true;
        armgt::aot::g_active_vo_port = main_port_;
    }
    int32_t handle = 1;
    armgt::aot::g_client.VideoOutOpen(handle);
    main_port_->is_open = true;
    return handle > 0 ? handle : 1;
}

void VideoOutDriver::Close(s32) {
    main_port_->is_open = false;
    main_port_->flip_rate = 0;
    main_port_->prev_index = -1;
    for (auto& label : main_port_->buffer_labels) {
        std::atomic_ref<u64>{label}.store(0, std::memory_order_release);
    }
    for (auto& g : main_port_->groups) g = BufferAttributeGroup{};
    for (auto& b : main_port_->buffer_slots) {
        b = VideoOutBuffer{};
        b.group_index = -1;
    }
}

VideoOutPort* VideoOutDriver::GetPort(s32 handle) {
    if (handle != 1) return nullptr;
    return main_port_;
}

int VideoOutDriver::RegisterBuffers(VideoOutPort* port, s32 startIndex, void* const* addresses,
                                    s32 bufferNum, const BufferAttribute* attribute) {
    const s32 group_index = port->FindFreeGroup();
    if (group_index >= static_cast<s32>(MaxDisplayBufferGroups)) {
        return ORBIS_VIDEO_OUT_ERROR_NO_EMPTY_SLOT;
    }
    if (startIndex < 0 || bufferNum <= 0 || startIndex + bufferNum > static_cast<s32>(MaxDisplayBuffers)) {
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }
    auto& group = port->groups[group_index];
    std::memcpy(&group.attrib, attribute, sizeof(BufferAttribute));
    group.is_occupied = true;

    std::array<uint64_t, MaxDisplayBuffers> raw_addrs{};
    for (s32 i = 0; i < bufferNum; ++i) {
        const auto addr = reinterpret_cast<uintptr_t>(addresses[i]);
        raw_addrs[i] = static_cast<uint64_t>(addr);
        port->buffer_slots[startIndex + i] = VideoOutBuffer{
            .group_index = group_index,
            .address_left = addr,
            .address_right = 0,
        };
        std::atomic_ref<u64>{port->buffer_labels[startIndex + i]}.store(0, std::memory_order_release);
        port->SignalVoLabel();
    }

    int32_t rc = group_index;
    if (armgt::aot::EnsureClientConnected()) {
        armgt::aot::g_client.VideoOutRegisterBuffers(
            1, static_cast<uint32_t>(startIndex), raw_addrs.data(),
            static_cast<uint32_t>(bufferNum), attribute->width, attribute->height,
            attribute->pitch_in_pixel, static_cast<uint32_t>(attribute->pixel_format),
            static_cast<uint32_t>(attribute->tiling_mode), rc);
    }
    std::fprintf(stderr,
                 "[armgt-native-gpu] VideoOutRegisterBuffers start=%d num=%d %ux%u pitch=%u fmt=%#x tile=%u -> %d\n",
                 startIndex, bufferNum, attribute->width, attribute->height,
                 attribute->pitch_in_pixel, static_cast<unsigned>(attribute->pixel_format),
                 static_cast<unsigned>(attribute->tiling_mode), group_index);
    std::fflush(stderr);
    return group_index;
}

int VideoOutDriver::UnregisterBuffers(VideoOutPort* port, s32 attributeIndex) {
    if (attributeIndex < 0 || attributeIndex >= static_cast<s32>(MaxDisplayBufferGroups) ||
        !port->groups[attributeIndex].is_occupied) {
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }
    port->groups[attributeIndex].is_occupied = false;
    for (auto& b : port->buffer_slots) {
        if (b.group_index == attributeIndex) b.group_index = -1;
    }
    return ORBIS_OK;
}

int VideoOutDriver::ChangeBufferAttribute(VideoOutPort* port, s32 attributeIndex,
                                          const BufferAttribute* attribute) {
    if (attributeIndex < 0 || attributeIndex >= static_cast<s32>(MaxDisplayBufferGroups) ||
        !port->groups[attributeIndex].is_occupied) {
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }
    std::scoped_lock lk{port->port_mutex};
    std::memcpy(&port->groups[attributeIndex].attrib, attribute, sizeof(BufferAttribute));
    return ORBIS_OK;
}

bool VideoOutDriver::SubmitFlip(VideoOutPort* port, s32 index, s64 flip_arg, bool is_eop) {
#ifdef __APPLE__
    thread_local bool s_flip_qos_set = false;
    if (!s_flip_qos_set) {
        s_flip_qos_set = true;
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
#endif
    {
        std::scoped_lock lk{port->port_mutex};
        if (index != -1 && port->flip_status.flip_pending_num > 16) return false;
        if (is_eop) ++port->flip_status.gc_queue_num;
        ++port->flip_status.flip_pending_num;
    }
    const auto result = armgt::aot::EnsureClientConnected()
        ? armgt::aot::g_client.VideoOutSubmitFlip(1, index, flip_arg, is_eop)
        : armgt::Status::Disconnected;
    {
        std::scoped_lock lk{port->port_mutex};
        if (result != armgt::Status::Ok) {
            --port->flip_status.flip_pending_num;
            if (is_eop) --port->flip_status.gc_queue_num;
            return false;
        }
        port->flip_status.submit_tsc = armgt::aot::active_read_tsc();
    }
    if (armgt::aot::EarlySubmitFlipEnabled() && !is_eop && index >= 0 &&
        index < static_cast<s32>(port->buffer_labels.size())) {
        uint32_t registered_bufs = 0;
        for (const auto& b : port->buffer_slots) {
            if (b.group_index >= 0) ++registered_bufs;
        }
        if (registered_bufs >= 3 && port->prev_index != index) {
            {
                std::unique_lock elk{armgt::aot::g_early_flip_mutex};
                armgt::aot::g_early_flip_cv.wait(elk, [] {
                    return armgt::aot::g_early_flips_in_flight == 0 ||
                           armgt::aot::g_stop_reverse.load(std::memory_order_acquire);
                });
                if (armgt::aot::g_stop_reverse.load(std::memory_order_acquire)) return true;
                ++armgt::aot::g_early_flips_in_flight;
            }
            constexpr auto ident =
                static_cast<u64>(Libraries::VideoOut::OrbisVideoOutInternalEventId::Flip);
            constexpr auto filter = armgt::aot::EventFilter::VideoOut;
            const auto udata = (static_cast<u64>(flip_arg) << 16) | ident;
            armgt::aot::CompleteVideoOutFlip(*port, index, flip_arg, false, ident, filter, udata);
        }
    }
    return true;
}

}  // namespace Libraries::VideoOut

// --- Libraries::Kernel shims used by gnmdriver.cpp & video_out.cpp ---
namespace Libraries::Kernel {

s32 sceKernelIsNeoMode() { return 0; }
u64 sceKernelReadTsc() { return armgt::aot::active_read_tsc(); }
u64 sceKernelGetProcessTime() { return armgt::aot::active_process_time_us(); }
u64 sceKernelGetTscFrequency() { return armgt::aot::active_tsc_frequency(); }

s32 sceKernelGetCompiledSdkVersion(s32* ver) {
    if (ver) *ver = static_cast<s32>(armgt::aot::active_compiled_sdk_version());
    return 0;
}

u64 sceKernelGetEventData(const OrbisKernelEvent* ev) {
    return ev ? ev->data : 0;
}

namespace {
std::mutex g_eq_proxy_mutex;
std::unordered_map<OrbisKernelEqueue, std::unique_ptr<EqueueInternal>> g_eq_proxies;
}  // namespace

EqueueInternal* GetEqueue(OrbisKernelEqueue eq) {
    if (!armgt::aot::equeue_exists(eq)) return nullptr;
    std::scoped_lock lk{g_eq_proxy_mutex};
    auto& proxy = g_eq_proxies[eq];
    if (!proxy) {
        proxy = std::make_unique<EqueueInternal>(eq, "armgt");
    }
    return proxy.get();
}

bool EqueueInternal::AddEvent(EqueueEvent& event) {
    return armgt::aot::equeue_add_event(
        m_handle, event.event.ident, static_cast<int16_t>(event.event.filter),
        event.event.flags, event.event.fflags, event.event.data, event.event.udata);
}

bool EqueueInternal::TriggerEvent(u64 ident, s16 filter, void* trigger_data) {
    return armgt::aot::equeue_trigger_event(m_handle, ident, filter, trigger_data);
}

bool EqueueInternal::RemoveEvent(u64 id, s16 filter) {
    return armgt::aot::equeue_remove_event(m_handle, id, filter);
}

}  // namespace Libraries::Kernel

namespace armgt::aot {

bool prepare_guest_memory_access(const void* ptr, size_t size, bool is_write) {
    if (!ptr || size == 0 || !g_connected.load(std::memory_order_acquire)) return false;
    const uint64_t start = reinterpret_cast<uint64_t>(ptr);
    if (start > UINT64_MAX - size) return false;
    const uint64_t first_page = start & ~armgt::kPs4PageMask;
    const uint64_t last_page = (start + size - 1) & ~armgt::kPs4PageMask;
    std::vector<uint64_t> fault_pages;
    {
        std::scoped_lock lk{g_prot_mutex};
        if (g_gpu_protected_pages.empty()) return false;
        for (uint64_t p = first_page;; p += armgt::kPs4PageSize) {
            auto it = g_gpu_protected_pages.find(p);
            if (it != g_gpu_protected_pages.end()) {
                const bool allowed =
                    (it->second.prot & PROT_WRITE) != 0 ||
                    (!is_write && (it->second.prot & PROT_READ) != 0);
                if (!allowed) fault_pages.push_back(p);
            }
            if (p == last_page) break;
        }
    }
    if (fault_pages.empty()) return false;
    static std::atomic<uint32_t> s_io_prot_logs{0};
    if (s_io_prot_logs.fetch_add(1, std::memory_order_relaxed) < 20) {
        std::fprintf(stderr, "[armgt-io-prot] %s addr=%#llx size=%zu lifted %zu protected pages\n",
                     is_write ? "write" : "read", static_cast<unsigned long long>(start),
                     size, fault_pages.size());
    }
    const int desired = is_write ? (PROT_READ | PROT_WRITE) : PROT_READ;
    std::size_t i = 0;
    while (i < fault_pages.size()) {
        const uint64_t run_start = fault_pages[i];
        uint64_t run_end = run_start + armgt::kPs4PageSize;
        ++i;
        while (i < fault_pages.size() && fault_pages[i] == run_end) {
            run_end += armgt::kPs4PageSize;
            ++i;
        }
        const uint64_t run_size = run_end - run_start;
        const auto fault = is_write
            ? g_client.GuestFaultWrite(run_start, run_size)
            : g_client.GuestFaultRead(run_start, run_size);
        if (fault.status != armgt::Status::Ok) {
            FailGpuRpc(is_write ? "GuestFaultWrite" : "GuestFaultRead", fault.status);
        }
        std::scoped_lock lk{g_prot_mutex};
        for (uint64_t p = run_start; p < run_end; p += armgt::kPs4PageSize) {
            auto it = g_gpu_protected_pages.find(p);
            if (it == g_gpu_protected_pages.end() ||
                (it->second.prot == PROT_NONE || (is_write && it->second.prot == PROT_READ))) {
                SetGuestPageProtectionLocked(p, armgt::kPs4PageSize, desired);
            }
        }
    }
    return true;
}

}  // namespace armgt::aot
