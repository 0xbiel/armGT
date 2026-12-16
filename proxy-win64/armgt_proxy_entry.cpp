// armGT Win64 Guest Proxy (libSceVideoOut.prx)
// Replaces in-process Vulkan/MoltenVK/SDL3 shadGT inside Wine with a tiny zero-copy
// shared-memory IPC proxy that talks directly to the native arm64 armgt-daemon on macOS.

#include <windows.h>
#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "armgt/client.hpp"
#include "armgt/protocol.hpp"
#include "ryty_gpu/ryty_pad_trigger_compose.h"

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

void ArmgtStartGuestProfiler();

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
} // namespace Core

// Global expected by gnmdriver.cpp
Frontend::WindowSDL* g_window = nullptr;

extern "C" {
extern void* g_ryty_export_targets[];
extern const char* const g_ryty_export_nids[];
extern const unsigned g_ryty_export_count;
volatile unsigned char g_ryty_library_ready = 0;
void RytyLibraryEnsureInit();
}

namespace {

constexpr std::int64_t kFlipForwardEq = -2;
constexpr std::int64_t kVblankForwardEq = -3;
constexpr std::uint32_t kScratchBackingSlot = armgt::kVideoOutScratchSlot;
constexpr std::size_t kScratchRegionBytes = 16u * 1024u * 1024u; // 16 MiB shared scratch + VO labels
constexpr std::size_t kScratchRingOffset = 0x10000u;             // 64 KiB reserved for VideoOutPort

// --- Dynamic lookup into Ryty's libkernel.prx ---
void* RytyExport(const char* module, const char* name) {
    HMODULE h = GetModuleHandleA(module);
    return h ? reinterpret_cast<void*>(GetProcAddress(h, name)) : nullptr;
}

template <typename T>
T RytyFunction(const char* module, const char* name) {
    return reinterpret_cast<T>(RytyExport(module, name));
}

// Convert Wine Z:\Volumes\SSD\... -> /Volumes/SSD/...
std::string WinPathToPosix(const char* win_path) {
    if (!win_path || !*win_path) return {};
    std::string s(win_path);
    if (s.size() >= 2 && (s[0] == 'Z' || s[0] == 'z') && s[1] == ':') {
        s.erase(0, 2);
    }
    for (char& c : s) {
        if (c == '\\') c = '/';
    }
    if (s.empty() || s[0] != '/') {
        s.insert(s.begin(), '/');
    }
    return s;
}

// --- Global armGT IPC client & shared backing registry ---
armgt::Client g_client;
std::mutex g_connect_mutex;
std::atomic<bool> g_connected{false};
std::atomic<bool> g_stop_reverse{false};
std::atomic<std::uint64_t> g_submit_count{0};

struct TrackedBacking {
    std::uint32_t slot = 0;
    std::uint64_t guest_vaddr = 0;
    std::uint64_t size_bytes = 0;
    std::uint64_t file_offset = 0;
    std::string posix_path;
};

std::mutex g_backing_mutex;
std::mutex g_backing_update_mutex;
std::vector<TrackedBacking> g_backings;
std::array<bool, armgt::kMaxBackingRegions> g_slot_used{};

// Shared scratch buffer (page 0..15 = VideoOutPort + buffer_labels, +64 KiB..16 MiB = DCB/CCB scratch ring).
std::mutex g_scratch_mutex;
std::uint8_t* g_scratch_base = nullptr;
std::size_t g_scratch_size = 0;
std::size_t g_scratch_cursor = kScratchRingOffset;
Libraries::VideoOut::VideoOutPort* g_active_vo_port = nullptr;

struct GuestPageProtection {
    DWORD permissions;
    std::uint64_t generation;
};

// Retain released pages until unmap. An access violation already raised by Wine can reach
// the handler just after another thread has restored that page's access.
std::mutex g_prot_mutex;
std::unordered_map<std::uint64_t, GuestPageProtection> g_gpu_protected_pages;
std::uint64_t g_prot_generation = 0;

// Equeue helpers into libkernel.prx
using AddEventFn = int (*)(std::int64_t, std::uintptr_t, std::int16_t, std::uint16_t,
                           std::uint32_t, std::intptr_t, void*, int, int);
using TriggerEventFn = int (*)(std::int64_t, std::uintptr_t, std::int16_t, void*);
using DeleteEventFn = int (*)(std::int64_t, std::uintptr_t, std::int16_t);
using ExistsFn = int (*)(std::int64_t);

[[noreturn]] void FailGpuRpc(const char* operation, armgt::Status status) {
    std::fprintf(stderr, "[armgt-proxy] %s failed (status=%d); stopping the guest\n",
                 operation, static_cast<int>(status));
    std::fflush(stderr);
    TerminateProcess(GetCurrentProcess(), ERROR_IO_DEVICE);
    std::abort();
}

// Callers hold the update lock through the RPC. A slot can be reused only after the old unmap is acknowledged.
template <typename Matches>
void UnmapTrackedBackings(Matches matches) {
    std::vector<std::uint32_t> retired;
    {
        std::scoped_lock lock{g_backing_mutex};
        std::erase_if(g_backings, [&](const TrackedBacking& backing) {
            if (backing.slot == kScratchBackingSlot || !matches(backing)) return false;
            retired.push_back(backing.slot);
            return true;
        });
    }
    if (retired.empty()) return;
    for (const auto slot : retired) {
        const auto status = g_client.UnmapBackingRegion(slot);
        if (status != armgt::Status::Ok && status != armgt::Status::NotMapped) {
            FailGpuRpc("UnmapBackingRegion", status);
        }
    }
    std::scoped_lock lock{g_backing_mutex};
    for (const auto slot : retired) g_slot_used[slot] = false;
}

// Win64 ABI of libScePad's PadPublishInputExplicit.
struct RytyPadInput {
    struct TouchPoint {
        bool active = false;
        std::uint16_t x = 0;
        std::uint16_t y = 0;
        std::uint8_t id = 0;
    };
    std::uint32_t buttons = 0;
    std::array<std::uint8_t, 4> sticks{};
    std::uint8_t l2 = 0;
    std::uint8_t r2 = 0;
    bool touch_left = false;
    bool touch_right = false;
    bool has_motion = false;
    std::array<float, 3> acceleration{0.0f, 9.80665f, 0.0f};
    std::array<float, 3> angular_velocity{};
    std::array<TouchPoint, 2> touch{};
    std::uint8_t device_kind = 0;
};
static_assert(sizeof(RytyPadInput) == 60);

DWORD WinProtFromPerms(std::uint32_t perms) {
    const bool r = (perms & 1u) != 0;
    const bool w = (perms & 2u) != 0;
    const bool x = (perms & 4u) != 0;
    if (x) {
        return w ? PAGE_EXECUTE_READWRITE : (r ? PAGE_EXECUTE_READ : PAGE_EXECUTE);
    }
    if (w) return PAGE_READWRITE;
    if (r) return PAGE_READONLY;
    return PAGE_NOACCESS;
}

bool SetGuestPageProtection(std::uint64_t address, std::size_t size, DWORD permissions) {
    DWORD previous = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(address), size, permissions, &previous)) {
        return false;
    }
    const auto page = address & ~armgt::kPs4PageMask;
    auto tracked = g_gpu_protected_pages.find(page);
    if (tracked == g_gpu_protected_pages.end()) {
        if (permissions == PAGE_NOACCESS || permissions == PAGE_READONLY) {
            g_gpu_protected_pages.emplace(page, GuestPageProtection{permissions, ++g_prot_generation});
        }
    } else if (tracked->second.permissions != permissions) {
        tracked->second = {permissions, ++g_prot_generation};
    }
    return true;
}

bool GuestAccessAllowed(DWORD protection, bool writing) {
    if (protection & PAGE_GUARD) return false;
    switch (protection & 0xff) {
    case PAGE_READWRITE:
    case PAGE_WRITECOPY:
    case PAGE_EXECUTE_READWRITE:
    case PAGE_EXECUTE_WRITECOPY:
        return true;
    case PAGE_READONLY:
    case PAGE_EXECUTE_READ:
        return !writing;
    default:
        return false;
    }
}

void ApplyGuestProtect(std::uint64_t vaddr, std::uint64_t size, std::uint32_t perms) {
    if (vaddr == 0 || size == 0) return;
    constexpr std::uint64_t kGuestMin = 0x200000000ull;
    constexpr std::uint64_t kGuestMax = 0xFC00000000ull;
    if (vaddr < kGuestMin || vaddr + size > kGuestMax) {
        return;
    }
    const DWORD win_prot = WinProtFromPerms(perms);

    std::uint64_t cur = vaddr;
    const std::uint64_t end = vaddr + size;
    while (cur < end) {
        const std::uint64_t next =
            std::min<std::uint64_t>(end, (cur + armgt::kPs4PageSize) & ~armgt::kPs4PageMask);
        std::scoped_lock lock{g_prot_mutex};
        SetGuestPageProtection(cur, next - cur, win_prot);
        cur = next;
    }
}

void ApplyGuestWriteBack(std::uint64_t vaddr, const std::uint8_t* bytes, std::uint32_t size) {
    if (vaddr == 0 || !bytes || size == 0) return;
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(reinterpret_cast<void*>(vaddr), &mbi, sizeof(mbi)) != sizeof(mbi) ||
        mbi.State != MEM_COMMIT) {
        return;
    }
    const bool writable =
        (mbi.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE)) != 0 &&
        (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0;
    if (writable) {
        std::memcpy(reinterpret_cast<void*>(vaddr), bytes, size);
        return;
    }
    DWORD old_prot = 0;
    if (VirtualProtect(reinterpret_cast<void*>(vaddr), size, PAGE_READWRITE, &old_prot)) {
        std::memcpy(reinterpret_cast<void*>(vaddr), bytes, size);
        DWORD ignored = 0;
        VirtualProtect(reinterpret_cast<void*>(vaddr), size, old_prot, &ignored);
    }
}

u64* FindVideoOutLabel(std::uintptr_t address) {
    auto* port = g_active_vo_port;
    if (!port) {
        return nullptr;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(port->buffer_labels.data());
    const auto offset = address - base;
    if (offset >= sizeof(port->buffer_labels) || offset % sizeof(u64) != 0) {
        return nullptr;
    }
    return &port->buffer_labels[offset / sizeof(u64)];
}

void CompleteVideoOutFlip(Libraries::VideoOut::VideoOutPort& port, s32 buffer_index,
                          s64 flip_arg, bool is_eop, u64 ident, std::int16_t filter, u64 udata) {
    {
        std::scoped_lock lk{port.port_mutex};
        auto& status = port.flip_status;
        ++status.count;
        status.process_time = Libraries::Kernel::sceKernelGetProcessTime();
        status.tsc = Libraries::Kernel::sceKernelReadTsc();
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
    static const auto trigger_fn =
        RytyFunction<TriggerEventFn>("libkernel.prx", "RytyEqueueTriggerEvent_nid_no_patch");
    if (trigger_fn) {
        for (auto eq : eqs) {
            trigger_fn(eq, ident, filter, reinterpret_cast<void*>(udata));
        }
    }
}

void ProcessOneReversePacket(const armgt::ReversePacket& pkt) {
    switch (pkt.opcode) {
    case armgt::ReverseOpcode::GuestPadInput: {
        using PublishInputFn = void (*)(const RytyPadInput&, std::uint32_t);
        static PublishInputFn publish = nullptr;
        if (!publish) {
            publish = RytyFunction<PublishInputFn>("libScePad.prx",
                                                   Ryty::PadTriggers::PublishExplicitNid);
        }
        if (publish) {
            const auto& pad = pkt.payload.pad;
            const RytyPadInput input{pad.buttons, pad.sticks, pad.l2, pad.r2};
            publish(input, Ryty::PadTriggers::ExplicitBoth);
        }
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
            std::uint32_t value = 0;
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
        auto* port = g_active_vo_port;
        if (port && flip.handle == 1 && flip.buffer_index >= -1 &&
            flip.buffer_index < static_cast<s32>(port->buffer_labels.size())) {
            constexpr auto ident =
                static_cast<u64>(Libraries::VideoOut::OrbisVideoOutInternalEventId::Flip);
            constexpr auto filter =
                static_cast<std::int16_t>(Libraries::Kernel::OrbisKernelEvent::Filter::VideoOut);
            const auto udata = (static_cast<u64>(flip.flip_arg) << 16) | ident;
            CompleteVideoOutFlip(*port, flip.buffer_index, flip.flip_arg, flip.is_eop != 0,
                                 ident, filter, udata);
        }
        break;
    }
    case armgt::ReverseOpcode::VideoOutFlipRejected: {
        const auto& flip = pkt.payload.video_flip;
        auto* port = g_active_vo_port;
        if (port && flip.handle == 1 && !flip.is_eop) {
            std::scoped_lock lk{port->port_mutex};
            if (port->flip_status.flip_pending_num > 0) --port->flip_status.flip_pending_num;
            std::fprintf(stderr, "[armgt-proxy] VideoOut flip rejected (buffer=%d arg=%lld status=%d)\n",
                         flip.buffer_index, static_cast<long long>(flip.flip_arg),
                         static_cast<std::int32_t>(pkt.flags));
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
                    std::fprintf(stderr, "[armgt-proxy] GPU flip arrived without its VideoOut lock label\n");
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
            if (auto* port = g_active_vo_port) {
                std::vector<Libraries::Kernel::OrbisKernelEqueue> eqs;
                u64 vcount = 0;
                {
                    std::scoped_lock lk{port->vo_mutex};
                    port->vblank_status.count++;
                    vcount = port->vblank_status.count;
                    port->vblank_status.process_time = Libraries::Kernel::sceKernelGetProcessTime();
                    port->vblank_status.tsc = Libraries::Kernel::sceKernelReadTsc();
                    eqs = port->vblank_events;
                    port->vblank_cv.notify_all();
                }
                static const auto trigger_fn =
                    RytyFunction<TriggerEventFn>("libkernel.prx", "RytyEqueueTriggerEvent_nid_no_patch");
                if (trigger_fn) {
                    for (auto eq : eqs) {
                        trigger_fn(eq, ev.ident, ev.filter,
                                   reinterpret_cast<void*>((ev.ident & 0xFFull) | (vcount << 16)));
                    }
                }
            }
        } else {
            static const auto trigger_fn =
                RytyFunction<TriggerEventFn>("libkernel.prx", "RytyEqueueTriggerEvent_nid_no_patch");
            if (trigger_fn) {
                trigger_fn(ev.eq_handle, ev.ident, ev.filter, reinterpret_cast<void*>(ev.udata));
            }
        }
        break;
    }
    case armgt::ReverseOpcode::GuestEqueueAdd: {
        const auto& ev = pkt.payload.equeue;
        static const auto add_fn =
            RytyFunction<AddEventFn>("libkernel.prx", "RytyEqueueAddEvent_nid_no_patch");
        if (add_fn) {
            add_fn(ev.eq_handle, ev.ident, ev.filter, ev.ev_flags, ev.fflags,
                   static_cast<std::intptr_t>(ev.data), reinterpret_cast<void*>(ev.udata), ev.mode,
                   ev.triggered);
        }
        break;
    }
    case armgt::ReverseOpcode::GuestEqueueRemove: {
        const auto& ev = pkt.payload.equeue;
        static const auto del_fn =
            RytyFunction<DeleteEventFn>("libkernel.prx", "RytyEqueueDeleteEvent_nid_no_patch");
        if (del_fn) {
            del_fn(ev.eq_handle, ev.ident, ev.filter);
        }
        break;
    }
    default:
        break;
    }
}

void ReverseLoopThread() {
    using namespace std::chrono;
    auto last_active = steady_clock::now();
    std::uint32_t spins = 0;
    while (!g_stop_reverse.load(std::memory_order_relaxed)) {
        armgt::ReversePacket pkt{};
        if (g_client.PollReversePacket(pkt)) {
            ProcessOneReversePacket(pkt);
            while (g_client.PollReversePacket(pkt)) {
                ProcessOneReversePacket(pkt);
            }
            last_active = steady_clock::now();
            spins = 0;
        } else {
            ++spins;
            if (spins < 512) {
                _mm_pause();
            } else if ((spins & 63u) == 0) {
                if (steady_clock::now() - last_active < milliseconds(4)) {
                    SwitchToThread();
                } else {
                    Sleep(1);
                }
            } else {
                _mm_pause();
            }
        }
    }
}

bool EnsureClientConnected() {
    if (g_connected.load(std::memory_order_acquire)) {
        return true;
    }
    std::scoped_lock lk{g_connect_mutex};
    if (g_connected.load(std::memory_order_acquire)) {
        return true;
    }
    const char* env_path = std::getenv("ARMGT_SHM_PATH");
    std::string shm_path = (env_path && *env_path) ? env_path : "Z:\\tmp\\armgt_gt7.shm";
    const auto st = g_client.Connect(shm_path, 15000);
    if (st != armgt::Status::Ok) {
        std::fprintf(stderr, "[armgt-proxy] ERROR: failed to connect to daemon at %s (status=%d)\n",
                     shm_path.c_str(), static_cast<int>(st));
        std::fflush(stderr);
        return false;
    }
    std::fprintf(stderr, "[armgt-proxy] Connected to native arm64 armgt-daemon at %s\n",
                 shm_path.c_str());
    std::fflush(stderr);
    g_connected.store(true, std::memory_order_release);
    std::thread(ReverseLoopThread).detach();
    return true;
}

bool IsRangeBacked(std::uint64_t addr, std::uint64_t size) {
    if (addr == 0 || size == 0) return false;
    std::scoped_lock lk{g_backing_mutex};
    for (const auto& b : g_backings) {
        if (addr >= b.guest_vaddr && addr + size <= b.guest_vaddr + b.size_bytes) {
            return true;
        }
    }
    return false;
}

bool EnsureScratchRegion() {
    std::scoped_lock lk{g_scratch_mutex};
    if (g_scratch_base != nullptr) return true;
    if (!EnsureClientConnected()) return false;

    using AllocSharedFn = int (*)(std::size_t, void**, char*, std::size_t);
    auto alloc_fn =
        RytyFunction<AllocSharedFn>("libkernel.prx", "ArmGtAllocSharedBacking_nid_no_patch");
    if (!alloc_fn) {
        std::fprintf(stderr,
                     "[armgt-proxy] WARNING: ArmGtAllocSharedBacking_nid_no_patch not found in libkernel.prx\n");
        std::fflush(stderr);
        return false;
    }
    void* va = nullptr;
    char win_path[512]{};
    if (alloc_fn(kScratchRegionBytes, &va, win_path, sizeof(win_path)) != 0 || !va) {
        std::fprintf(stderr, "[armgt-proxy] ERROR: ArmGtAllocSharedBacking failed\n");
        std::fflush(stderr);
        return false;
    }
    const std::string posix_path = WinPathToPosix(win_path);
    const auto st = g_client.MapBackingRegion(kScratchBackingSlot, reinterpret_cast<std::uint64_t>(va),
                                              kScratchRegionBytes, 0, 3u, posix_path);
    if (st != armgt::Status::Ok) {
        std::fprintf(stderr, "[armgt-proxy] ERROR: MapBackingRegion(scratch slot) failed (%d)\n",
                     static_cast<int>(st));
        std::fflush(stderr);
        return false;
    }
    g_scratch_base = static_cast<std::uint8_t*>(va);
    g_scratch_size = kScratchRegionBytes;
    g_scratch_cursor = kScratchRingOffset;
    {
        std::scoped_lock blk{g_backing_mutex};
        g_slot_used[kScratchBackingSlot] = true;
        g_backings.push_back(TrackedBacking{kScratchBackingSlot, reinterpret_cast<std::uint64_t>(va),
                                            kScratchRegionBytes, 0, posix_path});
    }
    std::fprintf(stderr, "[armgt-proxy] Shared 1:1 scratch+VO-label region mapped at %p (%s)\n",
                 va, posix_path.c_str());
    std::fflush(stderr);
    return true;
}

// Ensures [ptr, ptr+bytes) is visible to armgt-daemon; if already inside a mapped backing region,
// returns its 1:1 guest VA zero-copy; otherwise copies into the shared 16 MiB scratch ring.
std::uint64_t EnsureGpuReadable(const void* ptr, std::size_t bytes) {
    if (!ptr || bytes == 0) return 0;
    const auto addr = reinterpret_cast<std::uint64_t>(ptr);
    if (IsRangeBacked(addr, bytes)) {
        return addr;
    }
    if (!EnsureScratchRegion()) {
        return addr;
    }
    std::scoped_lock lk{g_scratch_mutex};
    const std::size_t aligned = (bytes + 63u) & ~std::size_t(63u);
    if (g_scratch_cursor + aligned > g_scratch_size) {
        g_scratch_cursor = kScratchRingOffset;
    }
    std::uint8_t* dst = g_scratch_base + g_scratch_cursor;
    std::memcpy(dst, ptr, bytes);
    g_scratch_cursor += aligned;
    return reinterpret_cast<std::uint64_t>(dst);
}

void StartFirstDrawWatcher() {
    char name[64];
    std::snprintf(name, sizeof(name), "Local\\RytyFirstDraw-%lu", GetCurrentProcessId());
    HANDLE event = CreateEventA(nullptr, TRUE, FALSE, name);
    if (event == nullptr) return;
    std::thread([event] {
        while (g_submit_count.load(std::memory_order_relaxed) == 0) {
            Sleep(2);
        }
        std::uint64_t last = g_submit_count.load(std::memory_order_relaxed);
        for (int drawing = 0; drawing < 5;) {
            Sleep(100);
            const std::uint64_t now = g_submit_count.load(std::memory_order_relaxed);
            drawing = now != last ? drawing + 1 : 0;
            last = now;
        }
        std::fprintf(stderr, "[armgt-proxy] First draws active; releasing Local\\RytyFirstDraw\n");
        std::fflush(stderr);
        SetEvent(event);
    }).detach();
}

// --- NID export registry (identical contract to ryty_library.cpp) ---
std::unordered_map<std::string, u64>& RegisteredSymbols() {
    static std::unordered_map<std::string, u64> symbols;
    return symbols;
}

constexpr unsigned MaxExports = 1024;
std::atomic<bool> g_missing_reported[MaxExports];

template <unsigned Index>
s64 PS4_SYSV_ABI MissingExport() {
    if (!g_missing_reported[Index].exchange(true)) {
        std::fprintf(stderr, "[armgt-proxy] unregistered export %s (returning 0)\n",
                     g_ryty_export_nids[Index]);
        std::fflush(stderr);
    }
    return 0;
}

template <unsigned... I>
void* MissingTarget(unsigned index, std::integer_sequence<unsigned, I...>) {
    static void* const table[] = {reinterpret_cast<void*>(&MissingExport<I>)...};
    return table[index];
}

void BindAllExports() {
    const auto& symbols = RegisteredSymbols();
    unsigned missing = 0;
    for (unsigned i = 0; i < g_ryty_export_count; ++i) {
        const auto it = symbols.find(g_ryty_export_nids[i]);
        if (it != symbols.end()) {
            g_ryty_export_targets[i] = reinterpret_cast<void*>(it->second);
        } else if (i < MaxExports) {
            g_ryty_export_targets[i] =
                MissingTarget(i, std::make_integer_sequence<unsigned, MaxExports>{});
            ++missing;
        } else {
            g_ryty_export_targets[i] = reinterpret_cast<void*>(&MissingExport<MaxExports - 1>);
            ++missing;
        }
    }
    std::fprintf(stderr, "[armgt-proxy] Bound %u/%u exports (%u stubbed IME/other)\n",
                 g_ryty_export_count - missing, g_ryty_export_count, missing);
    std::fflush(stderr);
}

std::once_flag g_init_once;

} // namespace

// --- Tiny Common:: memory / assert helpers for SlotVector & shadGT ASSERT macros ---
namespace Common {
void CommitMemoryPages(void* addr, std::size_t size) noexcept {
    VirtualAlloc(addr, size, MEM_COMMIT, PAGE_READWRITE);
}
void ReleaseMemoryPages(void* addr, std::size_t size) noexcept {
    if (addr) VirtualFree(addr, size, MEM_DECOMMIT);
}
} // namespace Common

void report_fatal_assertion(const char* file, int line, const char* func, fmt::string_view fmt_str,
                            fmt::format_args args) noexcept {
    auto msg = fmt::vformat(fmt_str, args);
    std::fprintf(stderr, "[armgt-proxy][FATAL][%s:%d %s] %s\n", file, line, func, msg.c_str());
    std::fflush(stderr);
}

void assert_fail_impl() {
    std::fprintf(stderr, "[armgt-proxy][FATAL] assert_fail_impl()\n");
    std::fflush(stderr);
}

void unreachable_impl() {
    std::fprintf(stderr, "[armgt-proxy][FATAL] unreachable_impl()\n");
    std::fflush(stderr);
}

// --- LinkSymbolImpl (used by LIB_FUNCTION macro in gnmdriver.cpp & video_out.cpp) ---
void LinkSymbolImpl(Core::Loader::SymbolsResolver*, char const* nid, char const*, u16, char const*,
                    u64 symbol, Core::Loader::SymbolType) {
    RegisteredSymbols().emplace(nid, symbol);
}

extern "C" void RytyLibraryEnsureInit() {
    std::call_once(g_init_once, [] {
        EnsureClientConnected();
        EnsureScratchRegion();

        Core::Emulator::InitElfInfo();

        static Frontend::WindowSDL dummy_window;
        g_window = &dummy_window;

        Core::Loader::SymbolsResolver resolver;
        Libraries::GnmDriver::RegisterLib(&resolver);
        Libraries::VideoOut::RegisterLib(&resolver);
        BindAllExports();
        StartFirstDrawWatcher();
        __atomic_store_n(&g_ryty_library_ready, 1, __ATOMIC_RELEASE);
    });
}

// System V ABI thunk dispatcher (identical to ryty_library.cpp)
__asm__(".att_syntax prefix\n"
        ".text\n"
        ".globl ryty_export_dispatch\n"
        "ryty_export_dispatch:\n"
        "    cmpb $0, g_ryty_library_ready(%rip)\n"
        "    jne 1f\n"
        "    pushq %rdi\n"
        "    pushq %rsi\n"
        "    pushq %rdx\n"
        "    pushq %rcx\n"
        "    pushq %r8\n"
        "    pushq %r9\n"
        "    pushq %r11\n"
        "    pushq %rax\n"
        "    subq $168, %rsp\n"
        "    movdqu %xmm0, 32(%rsp)\n"
        "    movdqu %xmm1, 48(%rsp)\n"
        "    movdqu %xmm2, 64(%rsp)\n"
        "    movdqu %xmm3, 80(%rsp)\n"
        "    movdqu %xmm4, 96(%rsp)\n"
        "    movdqu %xmm5, 112(%rsp)\n"
        "    movdqu %xmm6, 128(%rsp)\n"
        "    movdqu %xmm7, 144(%rsp)\n"
        "    call RytyLibraryEnsureInit\n"
        "    movdqu 32(%rsp), %xmm0\n"
        "    movdqu 48(%rsp), %xmm1\n"
        "    movdqu 64(%rsp), %xmm2\n"
        "    movdqu 80(%rsp), %xmm3\n"
        "    movdqu 96(%rsp), %xmm4\n"
        "    movdqu 112(%rsp), %xmm5\n"
        "    movdqu 128(%rsp), %xmm6\n"
        "    movdqu 144(%rsp), %xmm7\n"
        "    addq $168, %rsp\n"
        "    popq %rax\n"
        "    popq %r11\n"
        "    popq %r9\n"
        "    popq %r8\n"
        "    popq %rcx\n"
        "    popq %rdx\n"
        "    popq %rsi\n"
        "    popq %rdi\n"
        "1:\n"
        "    jmpq *(%r11)\n");

// --- AmdGpu::Liverpool proxy methods (called by gnmdriver.cpp) ---
namespace AmdGpu {

Liverpool::Liverpool() = default;
Liverpool::~Liverpool() = default;

void Liverpool::SubmitGfx(std::span<const u32> dcb, std::span<const u32> ccb) {
    if (!EnsureClientConnected()) return;
    armgt::CmdBufDesc desc{};
    if (!dcb.empty()) {
        desc.dcb_gpu_addr = EnsureGpuReadable(dcb.data(), dcb.size_bytes());
        desc.dcb_size_bytes = static_cast<std::uint32_t>(dcb.size_bytes());
    }
    if (!ccb.empty()) {
        desc.ccb_gpu_addr = EnsureGpuReadable(ccb.data(), ccb.size_bytes());
        desc.ccb_size_bytes = static_cast<std::uint32_t>(ccb.size_bytes());
    }
    g_client.SubmitCommandBuffers(&desc, 1);
    g_submit_count.fetch_add(1, std::memory_order_relaxed);
}

Common::SlotId Liverpool::AscQueues::Insert(VAddr ring, u32* read, u32 size, u32 pipe) {
    const auto slot = slots.Insert(ring, read, size, pipe);
    const auto status = g_client.MapComputeQueue(pipe, slot.index, ring,
                                                  reinterpret_cast<std::uint64_t>(read), size);
    if (status != armgt::Status::Ok) FailGpuRpc("MapComputeQueue", status);
    return slot;
}

void Liverpool::AscQueues::Erase(Common::SlotId slot) {
    const auto status = g_client.UnmapComputeQueue(slot.index + 1);
    if (status != armgt::Status::Ok) FailGpuRpc("UnmapComputeQueue", status);
    slots.Erase(slot);
}

void Liverpool::SubmitAsc(u32 gnm_vqid, std::span<const u32> acb) {
    if (acb.empty() || gnm_vqid == 0) return;
    const std::uint64_t addr = EnsureGpuReadable(acb.data(), acb.size_bytes());
    const auto status = g_client.SubmitAsc(gnm_vqid, addr, static_cast<std::uint32_t>(acb.size()));
    if (status != armgt::Status::Ok) FailGpuRpc("SubmitAsc", status);
    g_submit_count.fetch_add(1, std::memory_order_relaxed);
}

void Liverpool::SubmitDone() noexcept {
    if (!EnsureClientConnected()) return;
    g_client.SubmitDone();
}

bool Liverpool::IsGpuIdle() const noexcept {
    // Synchronous SubmitDone waits in armgt-daemon; report idle so gnmdriver doesn't deadlock
    // waiting on a separate submission_lock when GpuIdle already arrived.
    return true;
}

} // namespace AmdGpu

// --- Libraries::VideoOut::VideoOutDriver proxy methods (called by video_out.cpp) ---
namespace Libraries::VideoOut {

VideoOutDriver::VideoOutDriver(u32 width, u32 height) {
    if (EnsureScratchRegion() && g_scratch_base != nullptr) {
        main_port_ = new (g_scratch_base) VideoOutPort();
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
    g_active_vo_port = main_port_;
}

VideoOutDriver::~VideoOutDriver() {
    g_active_vo_port = nullptr;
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
    if (main_port_->is_open) {
        return ORBIS_VIDEO_OUT_ERROR_RESOURCE_BUSY;
    }
    if (!EnsureClientConnected()) {
        return ORBIS_VIDEO_OUT_ERROR_RESOURCE_BUSY;
    }
    std::int32_t handle = 1;
    g_client.VideoOutOpen(handle);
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
    if (group_index >= MaxDisplayBufferGroups) {
        return ORBIS_VIDEO_OUT_ERROR_NO_EMPTY_SLOT;
    }
    if (startIndex < 0 || bufferNum <= 0 || startIndex + bufferNum > MaxDisplayBuffers) {
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }
    auto& group = port->groups[group_index];
    std::memcpy(&group.attrib, attribute, sizeof(BufferAttribute));
    group.is_occupied = true;

    std::array<std::uint64_t, MaxDisplayBuffers> raw_addrs{};
    for (s32 i = 0; i < bufferNum; ++i) {
        const auto addr = reinterpret_cast<std::uintptr_t>(addresses[i]);
        raw_addrs[i] = static_cast<std::uint64_t>(addr);
        port->buffer_slots[startIndex + i] = VideoOutBuffer{
            .group_index = group_index,
            .address_left = addr,
            .address_right = 0,
        };
        std::atomic_ref<u64>{port->buffer_labels[startIndex + i]}.store(0, std::memory_order_release);
        port->SignalVoLabel();
    }

    std::int32_t rc = group_index;
    if (EnsureClientConnected()) {
        g_client.VideoOutRegisterBuffers(
            1, static_cast<std::uint32_t>(startIndex), raw_addrs.data(),
            static_cast<std::uint32_t>(bufferNum), attribute->width, attribute->height,
            attribute->pitch_in_pixel, static_cast<std::uint32_t>(attribute->pixel_format),
            static_cast<std::uint32_t>(attribute->tiling_mode), rc);
    }
    std::fprintf(stderr,
                 "[armgt-proxy] VideoOutRegisterBuffers start=%d num=%d %ux%u pitch=%u fmt=%u tile=%u -> %d\n",
                 startIndex, bufferNum, attribute->width, attribute->height,
                 attribute->pitch_in_pixel, static_cast<unsigned>(attribute->pixel_format),
                 static_cast<unsigned>(attribute->tiling_mode), group_index);
    std::fflush(stderr);
    return group_index;
}

int VideoOutDriver::UnregisterBuffers(VideoOutPort* port, s32 attributeIndex) {
    if (attributeIndex < 0 || attributeIndex >= MaxDisplayBufferGroups ||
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
    if (attributeIndex < 0 || attributeIndex >= MaxDisplayBufferGroups ||
        !port->groups[attributeIndex].is_occupied) {
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }
    std::scoped_lock lk{port->port_mutex};
    std::memcpy(&port->groups[attributeIndex].attrib, attribute, sizeof(BufferAttribute));
    return ORBIS_OK;
}

bool VideoOutDriver::SubmitFlip(VideoOutPort* port, s32 index, s64 flip_arg, bool is_eop) {
    {
        std::scoped_lock lk{port->port_mutex};
        if (index != -1 && port->flip_status.flip_pending_num > 16) {
            return false;
        }
        if (is_eop) ++port->flip_status.gc_queue_num;
        ++port->flip_status.flip_pending_num;
    }
    const auto result = EnsureClientConnected()
        ? g_client.VideoOutSubmitFlip(1, index, flip_arg, is_eop)
        : armgt::Status::Disconnected;
    std::scoped_lock lk{port->port_mutex};
    if (result != armgt::Status::Ok) {
        --port->flip_status.flip_pending_num;
        if (is_eop) --port->flip_status.gc_queue_num;
        return false;
    }
    port->flip_status.submit_tsc = Libraries::Kernel::sceKernelReadTsc();
    return true;
}

} // namespace Libraries::VideoOut

// --- Libraries::Kernel shims (forward to Ryty's libkernel.prx by NID) ---
namespace Libraries::Kernel {

s32 PS4_SYSV_ABI sceKernelIsNeoMode() { return 0; }

u64 PS4_SYSV_ABI sceKernelReadTsc() {
    using Fn = u64(PS4_SYSV_ABI*)();
    static const auto fn = RytyFunction<Fn>("libkernel.prx", "-2IRUCO--PM");
    return fn ? fn() : __rdtsc();
}

u64 PS4_SYSV_ABI sceKernelGetProcessTime() {
    using Fn = u64(PS4_SYSV_ABI*)();
    static const auto fn = RytyFunction<Fn>("libkernel.prx", "4J2sUJmuHZQ");
    return fn ? fn() : 0;
}

s32 PS4_SYSV_ABI sceKernelGetCompiledSdkVersion(s32* ver) {
    using Fn = s32(PS4_SYSV_ABI*)(s32*);
    static const auto fn = RytyFunction<Fn>("libkernel.prx", "WB66evu8bsU");
    if (fn) return fn(ver);
    if (ver) *ver = 0x09008000;
    return 0;
}

u64 PS4_SYSV_ABI sceKernelGetTscFrequency() {
    using Fn = u64(PS4_SYSV_ABI*)();
    static const auto fn = RytyFunction<Fn>("libkernel.prx", "1j3S3n-tTW4");
    return fn ? fn() : 1000000000ULL;
}

u64 PS4_SYSV_ABI sceKernelGetEventData(const OrbisKernelEvent* ev) {
    return ev ? ev->data : 0;
}

namespace {
std::mutex g_eq_mutex;
std::unordered_map<OrbisKernelEqueue, std::unique_ptr<EqueueInternal>> g_eqs;
} // namespace

EqueueInternal* GetEqueue(OrbisKernelEqueue eq) {
    static const auto exists =
        RytyFunction<ExistsFn>("libkernel.prx", "RytyEqueueExists_nid_no_patch");
    if (exists == nullptr || !exists(eq)) {
        return nullptr;
    }
    std::scoped_lock lk{g_eq_mutex};
    auto& proxy = g_eqs[eq];
    if (!proxy) {
        proxy = std::make_unique<EqueueInternal>(eq, "armgt");
    }
    return proxy.get();
}

bool EqueueInternal::AddEvent(EqueueEvent& event) {
    static const auto add =
        RytyFunction<AddEventFn>("libkernel.prx", "RytyEqueueAddEvent_nid_no_patch");
    if (!add) return false;
    int mode = 0;
    if (event.event.filter == OrbisKernelEvent::Filter::VideoOut) mode = 1;
    else if (event.event.filter == OrbisKernelEvent::Filter::User) mode = 2;
    return add(m_handle, event.event.ident, event.event.filter, event.event.flags,
               event.event.fflags, static_cast<std::intptr_t>(event.event.data), event.event.udata,
               mode, event.IsTriggered() ? 1 : 0) == 0;
}

bool EqueueInternal::TriggerEvent(u64 ident, s16 filter, void* trigger_data) {
    static const auto trig =
        RytyFunction<TriggerEventFn>("libkernel.prx", "RytyEqueueTriggerEvent_nid_no_patch");
    return trig != nullptr && trig(m_handle, ident, filter, trigger_data) == 0;
}

bool EqueueInternal::RemoveEvent(u64 id, s16 filter) {
    static const auto del =
        RytyFunction<DeleteEventFn>("libkernel.prx", "RytyEqueueDeleteEvent_nid_no_patch");
    return del != nullptr && del(m_handle, id, filter) == 0;
}

} // namespace Libraries::Kernel

// --- Ryty host hooks called by libkernel.prx & libc.prx ---
extern "C" {

__declspec(dllexport) void RytyGpuMapBacking(std::uint64_t address, std::uint64_t size,
                                             std::uint64_t file_offset, std::uint32_t prot,
                                             const char* win_path) {
    if (address == 0 || size == 0 || !win_path || !*win_path) return;
    if (!EnsureClientConnected()) return;

    const std::string posix_path = WinPathToPosix(win_path);
    std::scoped_lock update_lock{g_backing_update_mutex};
    UnmapTrackedBackings([&](const TrackedBacking& backing) {
        return backing.guest_vaddr < address + size && address < backing.guest_vaddr + backing.size_bytes;
    });
    std::uint32_t slot = armgt::kMaxBackingRegions;
    {
        std::scoped_lock lk{g_backing_mutex};
        for (std::uint32_t i = 0; i < kScratchBackingSlot; ++i) {
            if (!g_slot_used[i]) {
                slot = i;
                break;
            }
        }
    }
    if (slot >= kScratchBackingSlot) {
        std::fprintf(stderr, "[armgt-proxy] ERROR: out of backing region slots!\n");
        std::fflush(stderr);
        return;
    }
    const auto st = g_client.MapBackingRegion(slot, address, size, file_offset, prot, posix_path);
    if (st != armgt::Status::Ok) {
        std::fprintf(stderr,
                     "[armgt-proxy] WARNING: MapBackingRegion slot=%u va=0x%llx+0x%llx off=0x%llx (%s) failed (%d)\n",
                     slot, static_cast<unsigned long long>(address),
                     static_cast<unsigned long long>(size),
                     static_cast<unsigned long long>(file_offset), posix_path.c_str(),
                     static_cast<int>(st));
        FailGpuRpc("MapBackingRegion", st);
    }
    std::scoped_lock lk{g_backing_mutex};
    g_slot_used[slot] = true;
    g_backings.push_back(TrackedBacking{slot, address, size, file_offset, posix_path});
}

__declspec(dllexport) void RytyGpuMapMemory(std::uint64_t, std::uint64_t) {
    // Backing mapping is already notified with exact file path & offset via RytyGpuMapBacking.
}

__declspec(dllexport) void RytyGpuUnmapMemory(std::uint64_t address, std::uint64_t size) {
    if (address == 0 || size == 0 || !g_connected.load(std::memory_order_acquire)) return;
    std::scoped_lock update_lock{g_backing_update_mutex};
    UnmapTrackedBackings([&](const TrackedBacking& backing) {
        return backing.guest_vaddr >= address && backing.guest_vaddr + backing.size_bytes <= address + size;
    });
    {
        std::scoped_lock lk{g_prot_mutex};
        const std::uint64_t first = address & ~armgt::kPs4PageMask;
        const std::uint64_t end = (address + size + armgt::kPs4PageMask) & ~armgt::kPs4PageMask;
        for (std::uint64_t p = first; p < end; p += armgt::kPs4PageSize) {
            g_gpu_protected_pages.erase(p);
        }
    }
}

__declspec(dllexport) void RytyGpuMappingChanged(std::uint64_t, std::uint64_t) {}

__declspec(dllexport) void RytyGpuProtectionChanged(std::uint64_t address, std::uint64_t size) {
    if (address == 0 || size == 0 || !g_connected.load(std::memory_order_acquire)) return;
    const auto status = g_client.ProtectGuestRegion(address, size, 3u);
    if (status != armgt::Status::Ok) FailGpuRpc("ProtectGuestRegion", status);
}

__declspec(dllexport) void RytyGpuInvalidateMemory(std::uint64_t address, std::uint64_t size) {
    if (address == 0 || size == 0 || !g_connected.load(std::memory_order_acquire)) return;
    const auto status = g_client.InvalidateMemory(address, size);
    if (status != armgt::Status::Ok) FailGpuRpc("InvalidateMemory", status);
}

__declspec(dllexport) int RytyGpuHandleWriteFault(void* exception_pointers) {
    auto* pointers = static_cast<EXCEPTION_POINTERS*>(exception_pointers);
    if (!pointers || !pointers->ExceptionRecord ||
        pointers->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        pointers->ExceptionRecord->NumberParameters < 2) {
        return 0;
    }
    if (!g_connected.load(std::memory_order_acquire)) {
        return 0;
    }
    const std::uint64_t fault_addr =
        static_cast<std::uint64_t>(pointers->ExceptionRecord->ExceptionInformation[1]);
    const std::uint64_t page_addr = fault_addr & ~armgt::kPs4PageMask;
    const auto access = pointers->ExceptionRecord->ExceptionInformation[0];
    if (access > 1) return 0;
    const bool is_write = access == 1;

    std::optional<GuestPageProtection> tracked;
    MEMORY_BASIC_INFORMATION mbi{};
    {
        std::scoped_lock lk{g_prot_mutex};
        const auto page = g_gpu_protected_pages.find(page_addr);
        if (page != g_gpu_protected_pages.end()) {
            tracked = page->second;
            VirtualQuery(reinterpret_cast<void*>(fault_addr), &mbi, sizeof(mbi));
        }
    }
    if (tracked && mbi.State == MEM_COMMIT && GuestAccessAllowed(mbi.Protect, is_write)) {
        struct Retry {
            std::uint64_t address;
            std::uintptr_t instruction;
            std::uint64_t generation;
            bool operator==(const Retry&) const = default;
        };
        static thread_local Retry last_retry{};
        const Retry retry{fault_addr,
                          reinterpret_cast<std::uintptr_t>(pointers->ExceptionRecord->ExceptionAddress),
                          tracked->generation};
        if (last_retry == retry) return 0;
        last_retry = retry;
        return 1;
    }
    const auto blocked = [&] {
        return mbi.State == MEM_COMMIT &&
               (mbi.Protect == PAGE_NOACCESS || (is_write && mbi.Protect == PAGE_READONLY));
    };
    bool owned = tracked && blocked();
    if (!tracked) {
        const bool backed = IsRangeBacked(fault_addr, 1);
        static const bool verbose = std::getenv("ARMGT_PROXY_VERBOSE") != nullptr;
        const bool queried = (backed || (!is_write && verbose)) &&
            VirtualQuery(reinterpret_cast<void*>(fault_addr), &mbi, sizeof(mbi)) == sizeof(mbi);
        owned = backed && queried && blocked();
        static std::atomic<unsigned> unowned_reads{0};
        if (!owned && !is_write && verbose && unowned_reads.fetch_add(1) < 10) {
            std::fprintf(stderr,
                         "[armgt-proxy] read fault outside renderer protection: va=%llx "
                         "backed=%d state=%lx protect=%lx type=%lx alloc_protect=%lx\n",
                         static_cast<unsigned long long>(fault_addr), backed, mbi.State,
                         mbi.Protect, mbi.Type, mbi.AllocationProtect);
        }
    }
    if (!owned) {
        return 0;
    }

    const auto fault = is_write ? g_client.GuestFaultWrite(page_addr, armgt::kPs4PageSize)
                                : g_client.GuestFaultRead(page_addr, armgt::kPs4PageSize);
    if (fault.status != armgt::Status::Ok) {
        FailGpuRpc(is_write ? "GuestFaultWrite" : "GuestFaultRead", fault.status);
    }
    // The reply can precede the reverse ring's protection update. Finish the release here
    // only while Windows still denies that access.
    const DWORD desired = is_write ? PAGE_READWRITE : PAGE_READONLY;
    std::scoped_lock lock{g_prot_mutex};
    mbi = {};
    if (VirtualQuery(reinterpret_cast<void*>(fault_addr), &mbi, sizeof(mbi)) != sizeof(mbi)) {
        return 0;
    }
    if (blocked()) {
        return SetGuestPageProtection(page_addr, armgt::kPs4PageSize, desired) ? 1 : 0;
    }
    return mbi.State == MEM_COMMIT && GuestAccessAllowed(mbi.Protect, is_write) ? 1 : 0;
}

__declspec(dllexport) std::uint64_t RytyGpuGuestTsc() {
    return __rdtsc();
}

__declspec(dllexport) void RytyGpuHideSplashScreen() {}

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) ArmgtStartGuestProfiler();
    if (reason == DLL_PROCESS_DETACH) {
        g_stop_reverse.store(true, std::memory_order_relaxed);
    }
    return TRUE;
}

} // extern "C"
