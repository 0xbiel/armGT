// Native arm64 macOS core shims for running shadGT's video_core out-of-process in armGT.
// Guest memory is mapped 1:1 into armgt-daemon via GuestMemoryMap (0x7200000000..0xFC00000000),
// and page protection / equeue interrupts / non-UMA writebacks forward via HostBridgeCallbacks.

#include "armgt/guest_memory_map.hpp"
#include "armgt/shadgt_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <boost/icl/interval_set.hpp>
#include <fmt/format.h>
#include <xxhash.h>

#include "common/elf_info.h"
#include "common/guest_clock.h"
#include "common/logging/log.h"
#include "common/native_clock.h"
#include "common/rdtsc.h"
#include "common/read_capture.h"
#include "common/scm_rev.h"
#include "common/signal_context.h"
#include "common/srt_preflight.h"
#include "core/address_space.h"
#include "core/devtools/layer.h"
#include "core/emulator_settings.h"
#include "core/file_sys/ifile.h"
#include "core/guest_hash.h"
#include "core/libraries/kernel/equeue.h"
#include "core/libraries/kernel/kernel.h"
#include "core/libraries/kernel/process.h"
#include "core/libraries/kernel/threads.h"
#include "core/libraries/kernel/threads/exception.h"
#include "core/libraries/kernel/threads/pthread.h"
#include "core/libraries/kernel/time.h"
#include "core/libraries/keyboard/keyboard.h"
#include "core/libraries/mouse/sdl_mouse.h"
#include "core/libraries/system/systemservice.h"
#include "core/libraries/system/userservice.h"
#include "core/memory.h"
#include "emulator.h"
#include "imgui/big_picture/settings_dialog_layer.h"
#include "imgui/friends_layer.h"
#include "imgui/invitation_prompt_layer.h"
#include "imgui/notifications_layer.h"
#include "imgui/shadnet_notifications_layer.h"
#include "ryty_gpu/ryty_dlss.h"
#include "ryty_gpu/ryty_framegen.h"
#include "ryty_gpu/ryty_fsr3.h"
#include "ryty_gpu/ryty_guarded_backing_read.h"
#include "shader_recompiler/frontend/tessellation.h"
#include "video_core/buffer_cache/proto_import.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"

namespace Shader::Optimization {
extern thread_local u64 g_diag_compiling_hash;
}

namespace armgt {

namespace {
std::mutex g_bridge_mutex;
HostBridgeCallbacks g_bridge_callbacks;
std::string g_game_dir;
} // namespace

void SetHostBridgeCallbacks(const HostBridgeCallbacks& callbacks, const std::string& game_dir) {
    std::scoped_lock lk{g_bridge_mutex};
    g_bridge_callbacks = callbacks;
    g_game_dir = game_dir;
}

HostBridgeCallbacks GetHostBridgeCallbacks() {
    std::scoped_lock lk{g_bridge_mutex};
    return g_bridge_callbacks;
}

std::string GetConfiguredGameDir() {
    std::scoped_lock lk{g_bridge_mutex};
    return g_game_dir;
}

} // namespace armgt

namespace Common {

const char g_version[] = "armGT 0.1.0";
const bool g_is_release = false;
const char g_scm_rev[] = "armgt-arm64";
const char g_scm_branch[] = "main";
const char g_scm_desc[] = "armGT-native-arm64";
const char g_scm_remote_name[] = "origin";
const char g_scm_remote_url[] = "local";
const char g_scm_date[] = __DATE__;

const std::string GetRemoteNameFromLink() {
    return "armGT";
}

// SRT preflight is x86-64-specific; native arm64 uses zero-fault UMA reads directly.
SrtPreflightPolicy SrtPreflightPolicy::Parse(const char*, const char*, const char*, const char*,
                                             const char*) noexcept {
    return SrtPreflightPolicy{};
}
bool SrtPreflightPolicy::Emits(u64) const noexcept {
    return false;
}
std::string SrtPreflightPolicy::CacheToken() const {
    return "arm64-uma";
}
const char* SrtPreflightPolicy::ModeName() const noexcept {
    return "off";
}
const SrtPreflightPolicy& GetSrtPreflightPolicy() noexcept {
    static const SrtPreflightPolicy policy{};
    return policy;
}
bool SrtPreflightEnabled() noexcept {
    return false;
}
bool SrtPreflightNegativeHintEnabled() noexcept {
    return false;
}
bool SrtPreflightPageFilterEnabled() noexcept {
    return false;
}
bool RegisterSrtPreflightReader(void*, SrtPreflightReader, SrtPreflightEligible,
                                SrtReadWatchView) {
    return false;
}
void UnregisterSrtPreflightReader(void*) {}
SrtPreflightScope::SrtPreflightScope(const u8*, size_t) noexcept {}
SrtPreflightScope::~SrtPreflightScope() {}
bool SrtPreflightInProgress() noexcept {
    return false;
}
bool ConsumeSrtPreflightRefusedSite(const void*, VAddr) noexcept {
    return false;
}
u64 PS4_SYSV_ABI EnterSrtPreflight(const SrtPreflightInvocation*, const u8*, u64, u64,
                                   VAddr) noexcept {
    return 0;
}
void RecordSrtPreflight(SrtPreflightCounter) noexcept {}
void RecordSrtPreflightOwnership(CleanSrtOutcome) noexcept {}
SrtPreflightStats ReadSrtPreflightStats() noexcept {
    return SrtPreflightStats{};
}

namespace GuestClock {
namespace {
PausableCounter& Counter() {
    static auto* counter = new PausableCounter();
    return *counter;
}
thread_local bool g_is_gpu_command_thread = false;
} // namespace

bool Enabled() {
    return true;
}

u64 ReadTsc() {
    return Counter().Read([]() noexcept { return FencedRDTSC(); });
}

AccountingSnapshot SnapshotTsc() {
    return Counter().Snapshot([]() noexcept { return FencedRDTSC(); });
}

bool IsPaused() {
    return Counter().IsPaused();
}

void MarkGpuCommandThread() {
    g_is_gpu_command_thread = true;
}

void TakeHold() {
    Counter().PauseWithClock([]() noexcept { return FencedRDTSC(); });
}

void ReleaseHold() {
    Counter().ResumeWithClock([]() noexcept { return FencedRDTSC(); });
}

CompilePause::CompilePause() {
    if (g_is_gpu_command_thread) {
        active = true;
        start = std::chrono::steady_clock::now();
        Counter().PauseWithClock([]() noexcept { return FencedRDTSC(); });
    }
}

CompilePause::~CompilePause() {
    if (active) {
        Counter().ResumeWithClock([]() noexcept { return FencedRDTSC(); });
    }
}
} // namespace GuestClock

void* GetXmmPointer(void*, u8) {
    return nullptr;
}

void* GetRip(void* ctx) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (!ctx) return nullptr;
    auto* uc = static_cast<ucontext_t*>(ctx);
    return reinterpret_cast<void*>(uc->uc_mcontext->__ss.__pc);
#else
    (void)ctx;
    return nullptr;
#endif
}

u64 GetX64Gpr(void*, X64Gpr) {
    return 0;
}

void SetX64Gpr32(void*, X64Gpr, u32) {}

void IncrementRip(void* ctx, u64 length) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (!ctx) return;
    auto* uc = static_cast<ucontext_t*>(ctx);
    uc->uc_mcontext->__ss.__pc += length;
#else
    (void)ctx;
    (void)length;
#endif
}

bool IsWriteError(void* ctx) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (!ctx) return false;
    auto* uc = static_cast<ucontext_t*>(ctx);
    // ARM64 ESR_EL1 bit 6 (WnR) indicates a write abort.
    return (uc->uc_mcontext->__es.__esr & (1u << 6)) != 0;
#else
    (void)ctx;
    return false;
#endif
}

bool IsExecuteError(void* ctx) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (!ctx) return false;
    auto* uc = static_cast<ucontext_t*>(ctx);
    // ESR EC 0x20/0x21 = Instruction Abort.
    const u32 ec = (uc->uc_mcontext->__es.__esr >> 26) & 0x3Fu;
    return ec == 0x20u || ec == 0x21u;
#else
    (void)ctx;
    return false;
#endif
}

} // namespace Common

namespace Core::RytyMemory {

namespace {
std::atomic<OwnWriteObserver> g_own_write_observer{nullptr};
thread_local int g_guarded_reads = 0;
thread_local int g_guarded_backing_reads = 0;
} // namespace

VAddr MappedAreaEnd(VAddr virtual_addr, VAddr limit) {
    auto cb = armgt::GetHostBridgeCallbacks();
    if (!cb.memory_map) {
        return 0;
    }
    return cb.memory_map->MappedAreaEnd(virtual_addr, limit);
}

void NoteMappingChange(VAddr, u64) {}

bool InGuardedRead() {
    return g_guarded_reads != 0;
}

bool InGuardedBackingRead() {
    return g_guarded_backing_reads != 0;
}

bool TrackingMadeUnreadable(VAddr) {
    // Daemon never mprotects its own 1:1 mapping!
    return false;
}

bool IsGuestReadable(VAddr virtual_addr, u64 size) {
    auto cb = armgt::GetHostBridgeCallbacks();
    return cb.memory_map && cb.memory_map->IsValidMapping(virtual_addr, size);
}

bool IsWritableTarget(VAddr virtual_addr, u64 size) {
    if (virtual_addr == 0 || size == 0) {
        return false;
    }
    auto cb = armgt::GetHostBridgeCallbacks();
    return cb.memory_map && cb.memory_map->IsValidMapping(virtual_addr, size);
}

bool GuardedCopy(void* dest, const void* source, size_t size) {
    if (size == 0) {
        return true;
    }
    ++g_guarded_reads;
    const auto addr = reinterpret_cast<VAddr>(source);
    auto cb = armgt::GetHostBridgeCallbacks();
    bool ok = false;
    if (cb.memory_map && cb.memory_map->ReadNonFaulting(addr, dest, size, nullptr)) {
        ok = true;
    }
    static const auto traced_shader = [] {
        const char* setting = std::getenv("ARMGT_TRACE_TESS_SHADER");
        return setting ? std::strtoull(setting, nullptr, 16) : 0ULL;
    }();
    using TessConstants = Shader::TessellationDataConstantBuffer;
    if (traced_shader != 0 && size == sizeof(TessConstants) &&
        traced_shader == Shader::Optimization::g_diag_compiling_hash) {
        static std::atomic<unsigned> samples{0};
        if (samples.fetch_add(1, std::memory_order_relaxed) < 64) {
            TessConstants data{};
            if (ok) std::memcpy(&data, dest, sizeof(data));
            LOG_WARNING(Render_Vulkan,
                        "armGT tess constants shader={:#x} addr={:#x} copied={} mapped={} "
                        "ls_stride={} hs_stride={}",
                        traced_shader, addr, ok,
                        cb.memory_map && cb.memory_map->IsValidMapping(addr, size),
                        data.ls_stride, data.hs_cp_stride);
        }
    }
    --g_guarded_reads;
    return ok;
}

bool IsValidMapping(VAddr virtual_addr, u64 size) {
    auto cb = armgt::GetHostBridgeCallbacks();
    return cb.memory_map && cb.memory_map->IsValidMapping(virtual_addr, size);
}

void SetOwnWriteObserver(OwnWriteObserver observer) {
    g_own_write_observer.store(observer, std::memory_order_release);
}

std::vector<ExecRange> ExecRanges(VAddr virtual_addr, u64 size) {
    std::vector<ExecRange> ranges;
    if (size > 0) {
        ranges.push_back({virtual_addr, size, false});
    }
    return ranges;
}

u64 HashGuestMemory(VAddr address, u64 size) {
    if (size == 0) {
        return XXH3_64bits(nullptr, 0);
    }
    auto cb = armgt::GetHostBridgeCallbacks();
    if (cb.memory_map) {
        if (const u8* ptr = cb.memory_map->TranslateConst(address, size)) {
            return XXH3_64bits(ptr, size);
        }
    }
    thread_local std::vector<u8> bytes;
    bytes.resize(size);
    if (cb.memory_map) {
        cb.memory_map->CopySparse(address, bytes.data(), size);
    } else {
        std::memset(bytes.data(), 0, size);
    }
    return XXH3_64bits(bytes.data(), size);
}

} // namespace Core::RytyMemory

namespace Core {

struct AddressSpace::Impl {};

AddressSpace::AddressSpace() = default;
AddressSpace::~AddressSpace() = default;

void AddressSpace::Protect(VAddr virtual_addr, u64 size, MemoryPermission perms) {
    // CRITICAL OUT-OF-PROCESS WIN: Never mprotect armgt-daemon's own 1:1 UMA mapping!
    // Forward guest page protection changes to the x86-64 guest process over the reverse ring.
    auto cb = armgt::GetHostBridgeCallbacks();
    if (cb.on_protect) {
        cb.on_protect(virtual_addr, size, static_cast<std::uint32_t>(perms));
    }
}

boost::icl::interval_set<VAddr> AddressSpace::GetUsableRegions() {
    return {};
}

MemoryManager::MemoryManager() = default;
MemoryManager::~MemoryManager() = default;

bool MemoryManager::TryCopyAliasOnly(VAddr source, u8* dest, u64 size) {
    auto cb = armgt::GetHostBridgeCallbacks();
    return cb.memory_map && cb.memory_map->ReadNonFaulting(source, dest, size, nullptr);
}

u64 MemoryManager::ClampRangeSize(VAddr virtual_addr, u64 size) {
    static constexpr u64 MinSizeToClamp = 1ull << 30;
    if (size < MinSizeToClamp) {
        return size;
    }
    const VAddr end = RytyMemory::MappedAreaEnd(virtual_addr, virtual_addr + size);
    return end == 0 ? size : std::min<u64>(size, end - virtual_addr);
}

void MemoryManager::CopySparseMemory(VAddr virtual_addr, u8* dest, u64 size) {
    auto cb = armgt::GetHostBridgeCallbacks();
    if (cb.memory_map) {
        cb.memory_map->CopySparse(virtual_addr, dest, size);
    } else {
        std::memset(dest, 0, size);
    }
}

void MemoryManager::CopySparseMemory(VAddr virtual_addr, u8* dest, u64 size,
                                     const Common::ReadCapture* capture) {
    if (!capture) {
        CopySparseMemory(virtual_addr, dest, size);
        return;
    }
    capture->Copy(virtual_addr, dest, size,
                  [this](VAddr address, u8* to, u64 n) { CopySparseMemory(address, to, n); });
}

bool MemoryManager::TryWriteBacking(void* address, const void* data, u64 size,
                                    std::source_location) {
    const auto vaddr = reinterpret_cast<VAddr>(address);
    auto cb = armgt::GetHostBridgeCallbacks();
    if (cb.memory_map && cb.memory_map->WriteDirect(vaddr, data, size)) {
        return true;
    }
    if (cb.on_writeback) {
        return cb.on_writeback(vaddr, data, size);
    }
    return false;
}

std::string MemoryManager::DescribeBackingWrites(VAddr, u64) {
    return " none";
}

void MemoryManager::NoteEmulatorWrite(VAddr, u64, const void*, std::source_location) {}

std::string MemoryManager::DescribeAddress(VAddr addr) {
    return fmt::format("{:#x} (armGT UMA)", addr);
}

Emulator::Emulator() : memory{}, controllers{}, linker{} {
    auto& game_info = Common::ElfInfo::Instance();
    game_info.initialized = true;
    game_info.game_serial = "CUSA24769";
    game_info.title = "Gran Turismo 7";
    game_info.app_ver = "01.71";
    game_info.firmware_ver = 0x09000000;
    game_info.raw_firmware_ver = 0x09000000;
    game_info.sdk_ver = 0x09008000;

    const std::string configured_dir = armgt::GetConfiguredGameDir();
    if (!configured_dir.empty()) {
        game_info.game_folder = std::filesystem::path(configured_dir);
    } else {
        game_info.game_folder = std::filesystem::current_path() / "app0";
    }

    const auto sce_sys = game_info.game_folder / "sce_sys";
    if (std::ifstream splash{sce_sys / "pic1.png", std::ios::binary}) {
        game_info.splash_data.assign(std::istreambuf_iterator<char>{splash},
                                     std::istreambuf_iterator<char>{});
    }
}

Emulator::~Emulator() = default;

void Emulator::Shutdown() {}

namespace FileSys {
bool IsZArchiveFile(const std::filesystem::path&) {
    return false;
}
std::optional<std::vector<u8>> ReadGameFile(const std::filesystem::path&, std::string_view) {
    return std::nullopt;
}
} // namespace FileSys

namespace Devtools {
void Layer::SetupSettings() {}
void Layer::Draw() {}
bool Layer::ShouldKeepDrawing() {
    return false;
}
void Layer::DrawNullGpuNotice() {}
} // namespace Devtools

} // namespace Core

namespace Overlay {
void ToggleSimpleFps() {}
void ToggleQuitWindow() {}
void ShowVolume() {}
} // namespace Overlay

namespace Libraries::Kernel {

thread_local Pthread* g_curthread = nullptr;

Ucontext::Ucontext(siginfo_t const*, ucontext_t* raw_context) : host_context(raw_context) {}

bool Pthread::DispatchSignal(s32, Siginfo*, Ucontext*) {
    return false;
}

bool Pthread::DispatchPendingSignals(Siginfo*, Ucontext*) {
    return false;
}

s32 NativeToPosixErrno(s32 err) {
    return err;
}

s32 NativeToOrbisSignal(s32 sig) {
    return sig;
}

s32 PS4_SYSV_ABI sceKernelIsNeoMode() {
    return 0;
}

u64 PS4_SYSV_ABI sceKernelReadTsc() {
    return Dev::GetClock()->GetUptime();
}

u64 PS4_SYSV_ABI sceKernelGetProcessTime() {
    return Dev::GetClock()->GetTimeUS();
}

s32 PS4_SYSV_ABI sceKernelGetCompiledSdkVersion(s32* ver) {
    if (ver) {
        auto cb = armgt::GetHostBridgeCallbacks();
        *ver = cb.sdk_version ? cb.sdk_version : 0x09008000;
    }
    return 0;
}

u64 PS4_SYSV_ABI sceKernelGetTscFrequency() {
    return Dev::GetClock()->GetTscFrequency();
}

u64 PS4_SYSV_ABI sceKernelGetEventData(const OrbisKernelEvent* ev) {
    return ev ? ev->data : 0;
}

namespace Dev {
u64& GetInitialPtc() {
    static u64 initial_ptc = 0;
    return initial_ptc;
}
Common::NativeClock* GetClock() {
    static Common::NativeClock clock;
    return &clock;
}
} // namespace Dev

namespace {
constexpr int TriggerModeData = 0;
constexpr int TriggerModePs4Display = 1;
constexpr int TriggerModeUser = 2;

std::mutex g_equeue_mutex;
std::unordered_map<OrbisKernelEqueue, std::unique_ptr<EqueueInternal>> g_equeues;

struct HostThread {
    std::thread thread;
    void* result = nullptr;
};
} // namespace

EqueueInternal* GetEqueue(OrbisKernelEqueue eq) {
    if (eq == 0) {
        return nullptr;
    }
    std::scoped_lock lk{g_equeue_mutex};
    auto& proxy = g_equeues[eq];
    if (!proxy) {
        proxy = std::make_unique<EqueueInternal>(eq, "armgt");
    }
    return proxy.get();
}

bool EqueueInternal::AddEvent(EqueueEvent& event) {
    auto cb = armgt::GetHostBridgeCallbacks();
    if (!cb.on_equeue_add) {
        return true;
    }
    int mode = TriggerModeData;
    if (event.event.filter == OrbisKernelEvent::Filter::VideoOut) {
        mode = TriggerModePs4Display;
    } else if (event.event.filter == OrbisKernelEvent::Filter::User) {
        mode = TriggerModeUser;
    }
    return cb.on_equeue_add(static_cast<std::int64_t>(m_handle), event.event.ident,
                            event.event.filter, event.event.flags, event.event.fflags,
                            static_cast<std::int64_t>(event.event.data),
                            reinterpret_cast<std::uint64_t>(event.event.udata), mode,
                            event.IsTriggered() ? 1 : 0);
}

bool EqueueInternal::TriggerEvent(u64 ident, s16 filter, void* trigger_data) {
    auto cb = armgt::GetHostBridgeCallbacks();
    if (!cb.on_equeue_trigger) {
        return true;
    }
    return cb.on_equeue_trigger(static_cast<std::int64_t>(m_handle), ident, filter,
                                reinterpret_cast<std::uint64_t>(trigger_data));
}

bool EqueueInternal::RemoveEvent(u64 id, s16 filter) {
    auto cb = armgt::GetHostBridgeCallbacks();
    if (!cb.on_equeue_remove) {
        return true;
    }
    return cb.on_equeue_remove(static_cast<std::int64_t>(m_handle), id, filter);
}

int PS4_SYSV_ABI posix_pthread_attr_init(PthreadAttrT* attr) {
    if (attr) {
        *attr = nullptr;
    }
    return 0;
}

int PS4_SYSV_ABI posix_pthread_attr_destroy(PthreadAttrT* attr) {
    if (attr) {
        *attr = nullptr;
    }
    return 0;
}

int PS4_SYSV_ABI posix_pthread_create(PthreadT* thread, const PthreadAttrT*,
                                      PthreadEntryFunc start_routine, void* arg) {
    auto* host = new HostThread;
    host->thread = std::thread([host, start_routine, arg] { host->result = start_routine(arg); });
    *thread = reinterpret_cast<PthreadT>(host);
    return 0;
}

int PS4_SYSV_ABI posix_pthread_join(PthreadT pthread, void** thread_return) {
    auto* host = reinterpret_cast<HostThread*>(pthread);
    if (host->thread.joinable()) {
        host->thread.join();
    }
    if (thread_return) {
        *thread_return = host->result;
    }
    delete host;
    return 0;
}

int PS4_SYSV_ABI posix_pthread_detach(PthreadT pthread) {
    auto* host = reinterpret_cast<HostThread*>(pthread);
    host->thread.detach();
    return 0;
}

} // namespace Libraries::Kernel

namespace Libraries::SystemService {
static std::atomic<bool> g_splash_hidden{false};
static std::atomic<bool> g_game_drew{false};

bool IsSplashVisible() {
    if (Vulkan::PrecompileHoldsGame()) {
        return true;
    }
    return EmulatorSettings.IsShowSplash() &&
           !(g_splash_hidden.load(std::memory_order_relaxed) &&
             g_game_drew.load(std::memory_order_relaxed));
}

void NoteGameDrew() {
    g_game_drew.store(true, std::memory_order_relaxed);
}
} // namespace Libraries::SystemService

namespace Libraries::Keyboard {
bool PushSDLEvent(SDL_Event&) {
    return false;
}
} // namespace Libraries::Keyboard

namespace Libraries::Mouse {
bool PushSDLEvent(SDL_Event const&) {
    return false;
}
} // namespace Libraries::Mouse

namespace Libraries::UserService {
void AddUserServiceEvent(OrbisUserServiceEvent) {}
} // namespace Libraries::UserService

namespace ImGui::Friends {
void Register() {}
void Unregister() {}
void Toggle() {}
} // namespace ImGui::Friends

namespace ImGui::InvitationPrompt {
void Register() {}
void Unregister() {}
} // namespace ImGui::InvitationPrompt

namespace ImGui::ShadNetNotify {
void Register() {}
void Unregister() {}
} // namespace ImGui::ShadNetNotify

namespace ImGuiEmuSettings {
void OpenInGameSettingsDialog() {}
} // namespace ImGuiEmuSettings

namespace shadNotifications {
void QueueNotification(std::string, float, position, stockIcons) {}
void QueueNotification(std::string, float, position, std::vector<u8>, bool) {}
} // namespace shadNotifications

// No-op upscaler/framegen shims on macOS arm64 (FSR 1 + post-process pass remain active).
namespace Vulkan::RytyDlss {
bool Load() {
    return false;
}
void AddInstanceExtensions(std::vector<const char*>&, const std::vector<vk::ExtensionProperties>&) {}
void AddDeviceExtensions(vk::Instance, vk::PhysicalDevice,
                         const std::function<bool(std::string_view)>&) {}
bool Init(vk::Instance, vk::PhysicalDevice, vk::Device) {
    return false;
}
void Shutdown() {}
void Pass::Create(vk::Device, VmaAllocator, u32) {}
vk::ImageView Pass::Render(vk::CommandBuffer, vk::Image, vk::ImageView input, vk::Format,
                           vk::Extent2D, vk::Extent2D) {
    return input;
}
} // namespace Vulkan::RytyDlss

namespace Vulkan::RytyFsr3 {
Pass::~Pass() = default;
void Pass::Create(vk::Instance, vk::PhysicalDevice, vk::Device, VmaAllocator, u32) {}
vk::ImageView Pass::Render(vk::CommandBuffer, vk::Image, vk::ImageView input, vk::Format,
                           vk::Extent2D, vk::Extent2D, float, bool) {
    return input;
}
PFN_vkGetDeviceProcAddr DeviceProcAddrShim() {
    return nullptr;
}
} // namespace Vulkan::RytyFsr3

namespace Vulkan::RytyFrameGen {
FrameGen::~FrameGen() = default;
bool FrameGen::CreateSwapchain(const Instance&, const vk::SwapchainCreateInfoKHR&,
                               vk::SwapchainKHR&) {
    return false;
}
void FrameGen::Destroy() {}
vk::Result FrameGen::GetImages(vk::Device, vk::SwapchainKHR, std::vector<vk::Image>&) const {
    return vk::Result::eErrorFeatureNotPresent;
}
vk::Result FrameGen::Acquire(vk::Device, vk::SwapchainKHR, vk::Semaphore, u32*) const {
    return vk::Result::eErrorFeatureNotPresent;
}
vk::Result FrameGen::Present(vk::Queue, const vk::PresentInfoKHR&) const {
    return vk::Result::eErrorFeatureNotPresent;
}
void FrameGen::Prepare(vk::CommandBuffer, vk::SwapchainKHR, vk::Extent2D, bool) {}
bool Requested() {
    return false;
}
u64 ShownFrames() {
    return 0;
}
} // namespace Vulkan::RytyFrameGen

namespace VideoCore {
void ProtoImportTest(const Vulkan::Instance&, Vulkan::Scheduler&, VAddr, u64) {}
void ProtoImportSurvey(const Vulkan::Instance&, VAddr, VAddr) {}
void ProtoAliasTest(const Vulkan::Instance&, Vulkan::Scheduler&, VAddr) {}
VAddr GuestViewBase(VAddr) {
    return 0;
}
VAddr GuestViewEnd(VAddr, u64) {
    return 0;
}
vk::Buffer ImportGuestView(const Vulkan::Instance&, VAddr, u64, u64, VAddr*, VAddr*) {
    return nullptr;
}
} // namespace VideoCore

namespace Vulkan {
bool RytyGtsInRace() {
    return false;
}
void RytyWatchWrites(u64, u32, std::string) {}
} // namespace Vulkan

namespace Libraries::GnmDriver {
u64 PS4_SYSV_ABI sceGnmGetGpuCoreClockFrequency() {
    return 800000000ULL;
}
} // namespace Libraries::GnmDriver

struct SDL_Window;
namespace Frontend {
void SetWindowIcon(SDL_Window*, const std::vector<u8>&) {}
} // namespace Frontend
