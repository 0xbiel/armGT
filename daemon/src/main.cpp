#include "armgt/renderer_bridge.hpp"
#include "armgt/timeline_trace.hpp"
#include "self_profiler.hpp"
#ifdef ARMGT_DIRECT_ONLY
#include "direct_defaults.hpp"
#endif
#ifdef __APPLE__
#include "launch_services.hpp"
#endif

#ifdef ARMGT_HAS_SHADGT_RENDERER
#include "armgt/shadgt_engine.hpp"
#endif

#ifdef ARMGT_HAS_METAL_BACKEND
#include "armgt/metal_backend.hpp"
#include "armgt/metal_shader_preparation.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#ifdef ARMGT_HAS_SHADGT_RECOMPILER
#include "armgt/live_pad_publisher.hpp"
#include "armgt/shadgt_metal_graphics.hpp"
#include "armgt/shadgt_recompiler_bridge.hpp"
#endif
#endif

#include <atomic>
#include <chrono>
#include <csignal>
#include <algorithm>
#include <vector>
#include <unistd.h>
#include <signal.h>
#include <execinfo.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#if defined(ARMGT_DIRECT_ONLY) && (defined(ARMGT_HAS_SHADGT_RECOMPILER) || defined(ARMGT_HAS_SHADGT_RENDERER))
#error "Direct-only diagnostics must be linked without legacy guest shader compilers"
#endif

namespace {
std::atomic<bool> g_stop{false};
std::atomic<std::uint32_t> g_capture_requests{0};

void OnSignal(int sig) {
    static const char kTerm[] = "[armgt-daemon] SIGTERM received, shutting down\n";
    static const char kInt[] = "[armgt-daemon] SIGINT received, shutting down\n";
    if (sig == SIGTERM) (void)!::write(2, kTerm, sizeof(kTerm) - 1);
    else (void)!::write(2, kInt, sizeof(kInt) - 1);
    g_stop.store(true, std::memory_order_relaxed);
}

// macOS does not always leave a crash report for the daemon, so record fatal signals and a
// backtrace in daemon.log (stderr), then re-raise with the default action.
void OnFatalSignal(int sig, siginfo_t* info, void*) {
    char buf[160];
    const int n = std::snprintf(buf, sizeof(buf), "[armgt-daemon] FATAL signal %d (%s) addr=%p; backtrace:\n",
                                sig, sig == SIGSEGV ? "SIGSEGV" : sig == SIGBUS ? "SIGBUS" : sig == SIGABRT ? "SIGABRT"
                                    : sig == SIGILL ? "SIGILL" : sig == SIGFPE ? "SIGFPE" : sig == SIGTRAP ? "SIGTRAP" : "?",
                                info ? info->si_addr : nullptr);
    if (n > 0) (void)!::write(2, buf, static_cast<std::size_t>(std::min<int>(n, sizeof(buf) - 1)));
    void* frames[64];
    const int count = ::backtrace(frames, 64);
    ::backtrace_symbols_fd(frames, count, 2);
    ::signal(sig, SIG_DFL);
    ::raise(sig);
}

void InstallFatalSignalHandlers() {
    static std::vector<char> alt_stack(256 * 1024);
    stack_t ss{};
    ss.ss_sp = alt_stack.data();
    ss.ss_size = alt_stack.size();
    ::sigaltstack(&ss, nullptr);
    struct sigaction sa{};
    sa.sa_sigaction = OnFatalSignal;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    for (const int sig : {SIGSEGV, SIGBUS, SIGABRT, SIGILL, SIGFPE, SIGTRAP}) ::sigaction(sig, &sa, nullptr);
}

void OnCaptureSignal(int) {
    g_capture_requests.fetch_add(1, std::memory_order_relaxed);
}

void PrintUsage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --shm <path> [--backend headless"
#ifdef ARMGT_HAS_SHADGT_RENDERER
                 "|moltenvk"
#endif
#ifdef ARMGT_HAS_METAL_BACKEND
                 "|metal"
#endif
                 "]\n"
                 "          [--game-dir <app0>] [--user-dir <user>] [--width W] [--height H]\n"
                 "          [--base-width W] [--base-height H] [--fullscreen]\n"
                 "          [--metalfx off|spatial|temporal] [--metalfx-frame-interp]\n"
                 "          [--app-icon <png/icns>]\n"
                 "          [--live-input <command file>] [--capture-every seconds]\n"
                 "          [--max-ops <N>]\n",
                 prog);
#if defined(ARMGT_HAS_METAL_BACKEND) && (defined(ARMGT_HAS_SHADGT_RECOMPILER) || defined(ARMGT_DIRECT_ONLY))
    std::fprintf(stderr, "          [--metal-native-graphics (experimental, requires --backend metal)]\n");
    std::fprintf(stderr, "          [--native-present-trace <new output path>]\n");
    std::fprintf(stderr, "          [--live-input-only (native Metal, requires --live-input)]\n");
#endif
#ifdef ARMGT_HAS_LEGACY_VULKAN
    std::fprintf(stderr, "          [--moltenvk <dylib>] [--no-vulkan]\n"
                         "       %s --probe-vulkan [--moltenvk <dylib>]\n", prog);
#endif
}

#ifdef ARMGT_HAS_SHADGT_RENDERER
class ShadGtTarget final : public armgt::IRendererTarget {
public:
    explicit ShadGtTarget(armgt::ShadGtEngine& engine) : engine_(engine) {}
    void SubmitGfx(const std::uint32_t* dcb_ptr, std::uint32_t dcb_dwords,
                   const std::uint32_t* ccb_ptr, std::uint32_t ccb_dwords) override {
        engine_.SubmitGfx(dcb_ptr, dcb_dwords, ccb_ptr, ccb_dwords);
    }
    void SubmitDone() override { engine_.SubmitDone(); }
    void MapComputeQueue(std::uint32_t pipe_id, std::uint32_t queue_id, std::uint64_t ring_base,
                         std::uint64_t read_ptr_addr, std::uint32_t ring_size_dw) override {
        engine_.MapComputeQueue(pipe_id, queue_id, ring_base, read_ptr_addr, ring_size_dw);
    }
    void UnmapComputeQueue(std::uint32_t vqueue_id) override {
        engine_.UnmapComputeQueue(vqueue_id);
    }
    void DingDong(std::uint32_t vqueue_id, std::uint32_t next_offs_dw) override {
        engine_.DingDong(vqueue_id, next_offs_dw);
    }
    void SubmitAsc(std::uint32_t vqueue_id, const std::uint32_t* acb_ptr,
                   std::uint32_t acb_dwords, std::uint64_t) override {
        engine_.SubmitAsc(vqueue_id, acb_ptr, acb_dwords);
    }
    int VideoOutOpen() override { return engine_.VideoOutOpen(); }
    int VideoOutRegisterBuffers(int handle, int start_index, const std::uint64_t* addresses,
                                int buffer_num, std::uint32_t width, std::uint32_t height,
                                std::uint32_t pitch, std::uint32_t pixel_format,
                                std::uint32_t tiling_mode) override {
        return engine_.VideoOutRegisterBuffers(handle, start_index, addresses, buffer_num, width,
                                               height, pitch, pixel_format, tiling_mode);
    }
    bool VideoOutSubmitFlip(int handle, int buffer_index, std::int64_t flip_arg,
                            bool is_eop) override {
        return engine_.VideoOutSubmitFlip(handle, buffer_index, flip_arg, is_eop);
    }
    void HandleGuestFault(std::uint64_t guest_vaddr, std::uint64_t size, bool is_write) override {
        engine_.HandleGuestFault(guest_vaddr, size, is_write);
    }
    void NotifyMapMemory(std::uint64_t guest_vaddr, std::uint64_t size) override {
        engine_.NotifyMapMemory(guest_vaddr, size);
    }
    void NotifyUnmapMemory(std::uint64_t guest_vaddr, std::uint64_t size) override {
        engine_.NotifyUnmapMemory(guest_vaddr, size);
    }
    void NotifyProtectionChanged(std::uint64_t guest_vaddr, std::uint64_t size) override {
        engine_.NotifyProtectionChanged(guest_vaddr, size);
    }

private:
    armgt::ShadGtEngine& engine_;
};
#endif

#ifdef ARMGT_HAS_METAL_BACKEND
class DirectMetalTarget final : public armgt::IRendererTarget {
public:
    explicit DirectMetalTarget(armgt::DirectMetalBackend& metal) : metal_(metal) {}
    void SubmitGfx(const std::uint32_t* dcb_ptr, std::uint32_t dcb_dwords,
                   const std::uint32_t* ccb_ptr, std::uint32_t ccb_dwords) override {
        metal_.SubmitGfx(dcb_ptr, dcb_dwords, ccb_ptr, ccb_dwords);
    }
    void SubmitGfxAt(std::uint64_t dcb_gpu_addr, const std::uint32_t* dcb_ptr,
                     std::uint32_t dcb_dwords, const std::uint32_t* ccb_ptr,
                     std::uint32_t ccb_dwords, armgt::GraphicsSubmissionMode mode) override {
        metal_.SubmitGfx(dcb_ptr, dcb_dwords, ccb_ptr, ccb_dwords, dcb_gpu_addr, mode);
    }
    armgt::GraphicsSubmissionMode PrepareGraphicsIngress(std::span<const armgt::CmdBufDesc> buffers,
                                                         bool allow_async) override {
        return metal_.PrepareGraphicsIngress(buffers, allow_async);
    }
    void SubmitDone() override { metal_.SubmitDone(); }
    bool SubmissionIdle() const override { return metal_.SubmissionIdle(); }
    bool HasInFlightWork() const override { return metal_.HasInFlightWork(); }
    std::uint32_t IdleWaitReasonMask() const override { return metal_.IdleWaitReasonMask(); }
    void SetCompletionWakeCallback(std::function<void()> cb) override {
        metal_.SetCompletionWakeCallback(std::move(cb));
    }
    bool PollCompletions() override { return metal_.PollCompletions(); }
    void SynchronizeGuestMemory() override { metal_.SynchronizeGuestMemory(); }
    void SynchronizeGuestMemoryRange(std::uint64_t address, std::uint64_t size,
                                     bool is_new_map) override {
        metal_.SynchronizeGuestMemoryRange(address, size, is_new_map);
    }
    void NotifyMapMemory(std::uint64_t address, std::uint64_t size) override {
        metal_.NotifyMemoryMappingChanged(address, size);
    }
    void NotifyUnmapMemory(std::uint64_t address, std::uint64_t size) override {
        metal_.NotifyMemoryMappingChanged(address, size);
    }
    void MapComputeQueue(std::uint32_t pipe_id, std::uint32_t queue_id, std::uint64_t ring_base,
                         std::uint64_t read_ptr_addr, std::uint32_t ring_size_dw) override {
        metal_.MapComputeQueue(pipe_id, queue_id, ring_base, read_ptr_addr, ring_size_dw);
    }
    void UnmapComputeQueue(std::uint32_t vqueue_id) override {
        metal_.UnmapComputeQueue(vqueue_id);
    }
    void DingDong(std::uint32_t vqueue_id, std::uint32_t next_offs_dw) override {
        metal_.DingDong(vqueue_id, next_offs_dw);
    }
    void SubmitAsc(std::uint32_t vqueue_id, const std::uint32_t* acb_ptr,
                   std::uint32_t acb_dwords, std::uint64_t acb_gpu_addr) override {
        metal_.SubmitAsc(vqueue_id, acb_ptr, acb_dwords, acb_gpu_addr);
    }
    void SetDeferComputeFlush(bool defer) override {
        metal_.SetDeferComputeFlush(defer);
    }
    int VideoOutOpen() override { return metal_.VideoOutOpen(); }
    int VideoOutRegisterBuffers(int handle, int start_index, const std::uint64_t* addresses,
                                int buffer_num, std::uint32_t width, std::uint32_t height,
                                std::uint32_t pitch, std::uint32_t pixel_format,
                                std::uint32_t tiling_mode) override {
        return metal_.VideoOutRegisterBuffers(handle, start_index, addresses, buffer_num, width,
                                              height, pitch, pixel_format, tiling_mode);
    }
    bool VideoOutSubmitFlip(int handle, int buffer_index, std::int64_t flip_arg,
                            bool is_eop) override {
        return metal_.VideoOutSubmitFlip(handle, buffer_index, flip_arg, is_eop);
    }
    std::optional<armgt::Status> QueueVideoOutFlip(const armgt::VideoOutFlipPayload& flip) override {
        return metal_.QueueVideoOutFlip(flip);
    }
    void HandleGuestFault(std::uint64_t address, std::uint64_t size, bool is_write) override {
        if (is_write) metal_.NotifyGuestWrite(address, size);
    }

private:
    armgt::DirectMetalBackend& metal_;
};
#endif

} // namespace

int main(int argc, char** argv) {
#ifdef ARMGT_DIRECT_ONLY
    armgt::direct::ApplyDefaults();
#endif
#if defined(ARMGT_HAS_METAL_BACKEND) && !defined(ARMGT_DIRECT_ONLY)
    if (argc > 1 && std::strcmp(argv[1], "--prepare-shaders") == 0) {
        std::signal(SIGINT, OnSignal);
        std::signal(SIGTERM, OnSignal);
        std::signal(SIGPIPE, SIG_IGN);
        return armgt::PrepareMetalShaders(argc, argv, g_stop);
    }
#endif
#ifdef __APPLE__
    armgt::LaunchGuest guest;
    if (!armgt::ImportLaunchDescriptors(guest)) {
        std::fputs("[armgt-daemon] Failed to receive the Launch Services descriptors\n", stderr);
        return 2;
    }
#endif
    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);
    std::signal(SIGUSR1, OnCaptureSignal);
    InstallFatalSignalHandlers();
    armgt::StartSelfProfilerFromEnv();
    std::atexit([] { std::fprintf(stderr, "[armgt-daemon] process exiting\n"); });

    armgt::DaemonConfig cfg{};
    if (const char* env_backend = std::getenv("ARMGT_BACKEND"); env_backend && *env_backend) {
        cfg.backend = env_backend;
    }
    std::string capture_prefix = "/tmp/armgt_capture";
    std::string live_input_path;
#ifdef ARMGT_HAS_METAL_BACKEND
    std::uint32_t base_width = 0;
    std::uint32_t base_height = 0;
    armgt::MetalFxMode metalfx_mode = armgt::MetalFxMode::Off;
    bool metalfx_frame_interpolation = false;
    bool fullscreen = false;
    std::string app_icon_path;
#endif
#if defined(ARMGT_HAS_METAL_BACKEND) && (defined(ARMGT_HAS_SHADGT_RECOMPILER) || defined(ARMGT_DIRECT_ONLY))
    bool metal_native_graphics = false;
    bool live_input_only = false;
    std::string native_present_trace_path;
#endif
    std::uint32_t capture_every_sec = 0;
#ifdef ARMGT_HAS_LEGACY_VULKAN
    bool probe_vulkan = false;
#endif

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shm") == 0 && i + 1 < argc) {
            cfg.shm_path = argv[++i];
        } else if (std::strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            cfg.backend = argv[++i];
        } else if (std::strcmp(argv[i], "--capture-prefix") == 0 && i + 1 < argc) {
            capture_prefix = argv[++i];
        } else if (std::strcmp(argv[i], "--capture-every") == 0 && i + 1 < argc) {
            capture_every_sec = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--live-input") == 0 && i + 1 < argc) {
            live_input_path = argv[++i];
        } else if (std::strcmp(argv[i], "--game-dir") == 0 && i + 1 < argc) {
            cfg.game_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--user-dir") == 0 && i + 1 < argc) {
            cfg.user_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            cfg.window_width = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
            cfg.window_height = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
#ifdef ARMGT_HAS_METAL_BACKEND
        } else if (std::strcmp(argv[i], "--base-width") == 0 && i + 1 < argc) {
            base_width = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--base-height") == 0 && i + 1 < argc) {
            base_height = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--metalfx") == 0 && i + 1 < argc) {
            const char* mode_str = argv[++i];
            if (std::strcmp(mode_str, "off") == 0) {
                metalfx_mode = armgt::MetalFxMode::Off;
            } else if (std::strcmp(mode_str, "spatial") == 0) {
                metalfx_mode = armgt::MetalFxMode::Spatial;
            } else if (std::strcmp(mode_str, "temporal") == 0) {
                metalfx_mode = armgt::MetalFxMode::Temporal;
            } else {
                std::fprintf(stderr, "[armgt-daemon] Invalid --metalfx mode: %s (expected off|spatial|temporal)\n",
                             mode_str);
                return 2;
            }
        } else if (std::strcmp(argv[i], "--metalfx-frame-interp") == 0) {
            metalfx_frame_interpolation = true;
        } else if (std::strcmp(argv[i], "--fullscreen") == 0) {
            fullscreen = true;
        } else if (std::strcmp(argv[i], "--app-icon") == 0 && i + 1 < argc) {
            app_icon_path = argv[++i];
#endif
        } else if (std::strcmp(argv[i], "--max-ops") == 0 && i + 1 < argc) {
            cfg.max_ops = std::strtoull(argv[++i], nullptr, 10);
#if defined(ARMGT_HAS_METAL_BACKEND) && (defined(ARMGT_HAS_SHADGT_RECOMPILER) || defined(ARMGT_DIRECT_ONLY))
        } else if (std::strcmp(argv[i], "--metal-native-graphics") == 0) {
            metal_native_graphics = true;
        } else if (std::strcmp(argv[i], "--live-input-only") == 0) {
            live_input_only = true;
        } else if (std::strcmp(argv[i], "--native-present-trace") == 0 && i + 1 < argc) {
            native_present_trace_path = argv[++i];
            if (native_present_trace_path.empty()) {
                std::fprintf(stderr, "[armgt-daemon] --native-present-trace requires an output path\n");
                return 2;
            }
#endif
        } else if (std::strcmp(argv[i], "--no-vulkan") == 0) {
#ifdef ARMGT_HAS_LEGACY_VULKAN
            cfg.enable_vulkan = false;
        } else if (std::strcmp(argv[i], "--moltenvk") == 0 && i + 1 < argc) {
            cfg.moltenvk_path = argv[++i];
        } else if (std::strcmp(argv[i], "--probe-vulkan") == 0) {
            probe_vulkan = true;
#endif
        } else {
            PrintUsage(argv[0]);
            return 2;
        }
    }

#ifdef ARMGT_DIRECT_ONLY
    if (cfg.backend != "metal" || !metal_native_graphics || live_input_only || !live_input_path.empty()) {
        std::fprintf(stderr, "[armgt-direct-only] Requires native Metal and host controls\n");
        return 2;
    }
#endif
#if defined(ARMGT_HAS_METAL_BACKEND) && (defined(ARMGT_HAS_SHADGT_RECOMPILER) || defined(ARMGT_DIRECT_ONLY))
    if (metal_native_graphics && cfg.backend != "metal") {
        std::fprintf(stderr, "[armgt-daemon] --metal-native-graphics requires --backend metal\n");
        return 2;
    }
    if (!native_present_trace_path.empty() && !metal_native_graphics) {
        std::fprintf(stderr, "[armgt-daemon] --native-present-trace requires --metal-native-graphics\n");
        return 2;
    }
    if (live_input_only && (!metal_native_graphics || live_input_path.empty())) {
        std::fprintf(stderr, "[armgt-daemon] --live-input-only requires --metal-native-graphics and --live-input\n");
        return 2;
    }
#endif

#ifdef ARMGT_HAS_LEGACY_VULKAN
    if (probe_vulkan) {
        armgt::VulkanContext vk;
        const auto st = vk.Initialize(cfg.moltenvk_path);
        if (st != armgt::Status::Ok) {
            std::fprintf(stderr, "[armgt-daemon] Vulkan probe failed: %s\n", vk.LastError().c_str());
            return 1;
        }
        std::uint64_t submit_ns = 0;
        const auto sub_st = vk.SubmitNoopAndWait(&submit_ns);
        const auto& info = vk.Info();
        std::printf("armgt-vulkan-probe: arch=%s device=\"%s\" loader=\"%s\" qf=%u submit_us=%.2f status=%d\n",
                    info.native_arm64 ? "arm64" : "non-arm64",
                    info.device_name.c_str(),
                    info.loader_path.c_str(),
                    info.graphics_queue_family,
                    static_cast<double>(submit_ns) / 1000.0,
                    static_cast<int>(sub_st));
        return sub_st == armgt::Status::Ok ? 0 : 1;
    }
#endif

    if (cfg.shm_path.empty()) {
        PrintUsage(argv[0]);
        return 2;
    }

    armgt::RendererBridge bridge;

#ifdef ARMGT_HAS_SHADGT_RENDERER
    std::unique_ptr<armgt::ShadGtEngine> shadgt_engine;
    std::unique_ptr<ShadGtTarget> shadgt_target;
#endif
#ifdef ARMGT_HAS_METAL_BACKEND
    std::unique_ptr<armgt::DirectMetalBackend> metal_backend;
    std::unique_ptr<DirectMetalTarget> metal_target;
#endif

    // Initialize windowed backend on macOS main thread (AppKit/Cocoa requirement).
    if (cfg.backend == "moltenvk") {
#ifdef ARMGT_HAS_SHADGT_RENDERER
        shadgt_engine = std::make_unique<armgt::ShadGtEngine>();
        armgt::ShadGtEngineConfig ecfg{};
        ecfg.window_width = cfg.window_width;
        ecfg.window_height = cfg.window_height;
        ecfg.game_dir = cfg.game_dir;
        ecfg.user_dir = cfg.user_dir.empty() ? "/tmp/armgt_user" : cfg.user_dir;
        ecfg.moltenvk_path = cfg.moltenvk_path;

        armgt::HostBridgeCallbacks cb{};
        cb.memory_map = &bridge.Memory();
        ecfg.live_input_path = live_input_path;
        cb.on_pad_input = [&bridge](const armgt::PadInput& input) {
            return bridge.EmitGuestPadInput(input);
        };
        cb.on_protect = [&bridge](std::uint64_t va, std::uint64_t sz, std::uint32_t perms) {
            bridge.EmitGuestProtect(va, sz, perms);
        };
        cb.on_equeue_add = [&bridge](std::int64_t eq, std::uint64_t id, std::int16_t flt,
                                     std::uint16_t flg, std::uint32_t fflg, std::int64_t data,
                                     std::uint64_t udata, int mode, int trig) {
            return bridge.EmitGuestEqueueAdd(eq, id, flt, flg, fflg, data, udata, mode, trig);
        };
        cb.on_equeue_trigger = [&bridge](std::int64_t eq, std::uint64_t id, std::int16_t flt,
                                         std::uint64_t tdata) {
            return bridge.EmitGuestEqueueTrigger(eq, id, flt, tdata);
        };
        cb.on_equeue_remove = [&bridge](std::int64_t eq, std::uint64_t id, std::int16_t flt) {
            return bridge.EmitGuestEqueueRemove(eq, id, flt);
        };
        cb.on_writeback = [&bridge](std::uint64_t va, const void* data, std::uint64_t sz) {
            return bridge.EmitGuestWriteBack(va, data, sz);
        };

        if (!shadgt_engine->Initialize(ecfg, cb)) {
            std::fprintf(stderr, "[armgt-daemon] ShadGtEngine init failed: %s\n",
                         shadgt_engine->LastError().c_str());
            return 1;
        }
        shadgt_target = std::make_unique<ShadGtTarget>(*shadgt_engine);
        bridge.SetTarget(shadgt_target.get());
#else
        std::fprintf(stderr, "[armgt-daemon] moltenvk backend not compiled in\n");
        return 1;
#endif
    } else if (cfg.backend == "metal") {
#ifdef ARMGT_HAS_METAL_BACKEND
        metal_backend = std::make_unique<armgt::DirectMetalBackend>();
        armgt::MetalBackendConfig mcfg{};
        mcfg.window_width = cfg.window_width;
        mcfg.window_height = cfg.window_height;
        mcfg.base_width = base_width;
        mcfg.base_height = base_height;
        mcfg.metalfx_mode = metalfx_mode;
        mcfg.metalfx_frame_interpolation = metalfx_frame_interpolation;
        mcfg.fullscreen = fullscreen;
        mcfg.app_icon_path = app_icon_path;
        mcfg.game_dir = cfg.game_dir;
        mcfg.user_dir = cfg.user_dir;
#ifdef ARMGT_HAS_SHADGT_RECOMPILER
        if (!cfg.user_dir.empty()) {
            armgt::OpenMetalGraphicsStageCache(cfg.user_dir);
        }
#endif
        // A terminal compute capture needs scanout readback but no host window.
        mcfg.create_window = std::getenv("ARMGT_STOP_BEFORE_CS") == nullptr;
        mcfg.publish_graphics_flip = [&bridge](const armgt::MetalGraphicsPm4Flip& flip) {
            std::optional<armgt::RendererBridge::GuestLabelWrite> completion;
            if (flip.completion_label) {
                completion.emplace(flip.completion_label->address, flip.completion_label->value);
            }
            return bridge.TryEmitGraphicsFlip(flip.lock.address, completion,
                                              flip.graphics_eop_interrupt);
        };
        mcfg.publish_graphics_irq = [&bridge](std::uint32_t irq) {
            return bridge.TryEmitGraphicsInterrupt(static_cast<armgt::GraphicsInterrupt>(irq));
        };
        mcfg.publish_flip_completed = [&bridge](const armgt::VideoOutFlipPayload& flip) {
            return bridge.TryEmitFlipCompleted(flip);
        };
        mcfg.publish_queued_flip_result = [&bridge](const armgt::VideoOutFlipPayload& flip, armgt::Status status) {
            return bridge.TryEmitQueuedFlipResult(flip, status);
        };
        // The guest runtime raises VideoOut vblank from its own 60 Hz timer, like the PS4 display
        // controller. Renderer-driven vblanks followed the frame loop and dropped late ticks,
        // slowing the game to the render frame rate. ARMGT_GUEST_VBLANK=0 restores them.
        if (const char* guest_vblank = std::getenv("ARMGT_GUEST_VBLANK");
            guest_vblank && std::strcmp(guest_vblank, "0") == 0) {
            mcfg.publish_vblank = [&bridge]() {
                return bridge.TryEmitVideoOutVblank();
            };
        }
        const char* tex_watch = std::getenv("ARMGT_METAL_TEX_WATCH");
        if (!tex_watch || std::strcmp(tex_watch, "0") != 0) {
            mcfg.protect_guest_memory = [&bridge](std::uint64_t va, std::uint64_t sz, std::uint32_t perms) {
                return bridge.TryEmitGuestProtectSeq(va, sz, perms);
            };
            mcfg.protect_ack_seq = [&bridge]() {
                return bridge.ProtectAckSeq();
            };
        }
#if defined(ARMGT_HAS_SHADGT_RECOMPILER) || defined(ARMGT_DIRECT_ONLY)
        mcfg.native_present_trace_path = native_present_trace_path;
#ifdef ARMGT_HAS_SHADGT_RECOMPILER
        mcfg.compile_empty_compute = &armgt::CompileMinimalGcnComputeToSpirv;
#endif
        if (metal_native_graphics) {
            // Keep compute results GPU-resident and commit ACE work without CPU waits
            // (the PS4 GFX + ACE model) by default; allow opting out via ARMGT_METAL_ASYNC_COMPUTE=0.
            const char* async_compute = std::getenv("ARMGT_METAL_ASYNC_COMPUTE");
            mcfg.async_compute_execution = !async_compute || std::strcmp(async_compute, "0") != 0;
            const char* concurrent_ace = std::getenv("ARMGT_ACE_CONCURRENT");
            mcfg.concurrent_ace_dispatches = !concurrent_ace || std::strcmp(concurrent_ace, "0") != 0;
            const char* reinterpret = std::getenv("ARMGT_GPU_COLOR_REINTERPRET");
            mcfg.gpu_color_reinterpret = !reinterpret || std::strcmp(reinterpret, "0") != 0;
            mcfg.defer_private_ace_releases = true;
            const char* prioritize_ace = std::getenv("ARMGT_ACE_DOORBELL_YIELD");
            if (!prioritize_ace || std::strcmp(prioritize_ace, "0") != 0) {
                mcfg.compute_doorbell_pending = [&bridge] { return bridge.ComputeDoorbellPending(); };
            }
            mcfg.uma_small_buffers = true;
            mcfg.enable_capture_readback = !mcfg.create_window || (capture_every_sec > 0);
            // The parallel compiler preserves draw order. Only the explicit preview mode
            // may omit unresolved draws: even one missing pass can corrupt later lighting.
            const char* async_shaders = std::getenv("ARMGT_METAL_ASYNC_SHADERS");
            mcfg.async_shader_compilation = async_shaders && std::strcmp(async_shaders, "1") == 0;
            if (mcfg.async_shader_compilation) {
                std::fprintf(stderr, "[armgt-metal] Preview mode may skip draws during shader compilation\n");
            }
            if (mcfg.async_compute_execution) {
                std::fprintf(stderr, "[armgt-metal] Async GPU-resident compute enabled\n");
            }
#ifdef ARMGT_DIRECT_ONLY
            if (!armgt::MetalDirectAvailable()) {
                std::fprintf(stderr, "[armgt-direct-only] AIR tools unavailable, stopping\n");
                return 2;
            }
            mcfg.user_dir.clear();
            mcfg.window_title = "armGT Direct only | Diagnostic preview";
            mcfg.async_shader_compilation = true;
            mcfg.compile_graphics_programs.direct_only = true;
            mcfg.compile_graphics_programs.direct_fragment = &armgt::CompileMetalDirectFragment;
            std::fprintf(stderr, "[armgt-direct-only] vertex=AIR fragment=AIR legacy_compiler=absent "
                                 "legacy_cache=off unsupported=skip\n");
#else
            mcfg.compile_compute_program = &armgt::CompileMetalComputeProgram;
            mcfg.compile_graphics_programs = {
                &armgt::CompileMetalRasterPrograms, &armgt::CompileMetalPatchPrograms,
                &armgt::CompileMetalGeometryPrograms,
            };
            mcfg.compile_graphics_programs.restore_raster = &armgt::RestoreMetalRasterPrograms;
            mcfg.compile_graphics_programs.fragment_transition = &armgt::FindMetalFragmentTransition;
            const char* direct = std::getenv("ARMGT_DIRECT_SHADERS");
            if (direct && std::strcmp(direct, "1") == 0) {
                if (mcfg.async_shader_compilation && armgt::MetalDirectAvailable()) {
                    mcfg.compile_graphics_programs.direct_fragment = &armgt::CompileMetalDirectFragment;
                    const auto* vertex = std::getenv("ARMGT_DIRECT_VERTEX");
                    std::fprintf(stderr, "[armgt-metal] Experimental armGT Direct AIR %s enabled\n",
                        vertex && std::strcmp(vertex, "1") == 0 ? "vertex + fragment" : "fragments");
                } else {
                    std::fprintf(stderr, "[armgt-metal] Direct requires asynchronous shaders and compatible Metal tools\n");
                }
            }
#endif
            std::fprintf(stderr, "[armgt-metal] Experimental native graphics enabled\n");
        }
#endif
        if (!metal_backend->Initialize(mcfg, &bridge.Memory())) {
            std::fprintf(stderr, "[armgt-daemon] DirectMetalBackend init failed: %s\n",
                         metal_backend->LastError().c_str());
            return 1;
        }
        metal_target = std::make_unique<DirectMetalTarget>(*metal_backend);
        bridge.SetTarget(metal_target.get());
#else
        std::fprintf(stderr, "[armgt-daemon] direct metal backend not compiled in\n");
        return 1;
#endif
    }

    const auto st = bridge.Start(cfg);
    if (st != armgt::Status::Ok) {
        std::fprintf(stderr, "[armgt-daemon] Failed to start on %s (status=%d)\n",
                     cfg.shm_path.c_str(), static_cast<int>(st));
        return 1;
    }

    std::printf("[armgt-daemon] Ready (arch=arm64, backend=%s, shm=%s)\n",
                cfg.backend.c_str(), cfg.shm_path.c_str());
    std::fflush(stdout);

#ifdef __APPLE__
    if (!guest.Start(g_stop)) {
        std::fprintf(stderr, "[armgt-daemon] Failed to start the native game: %s\n", std::strerror(errno));
        return 2;
    }
#endif

    if (cfg.backend == "headless") {
        bridge.RunLoop(g_stop);
    } else {
        std::atomic<bool> worker_done{false};
        std::thread bridge_thread([&] {
            bridge.RunLoop(g_stop);
            worker_done.store(true, std::memory_order_release);
        });

#ifdef ARMGT_HAS_SHADGT_RECOMPILER
        armgt::LivePadPublisher metal_pad;
        const auto publish_pad = [&bridge](const armgt::PadInput& pad) {
            return bridge.EmitGuestPadInput(pad);
        };
#endif
        std::uint32_t captures_taken = 0;
        std::uint32_t capture_requests_handled = 0;
        auto last_capture = std::chrono::steady_clock::now();
#ifdef ARMGT_HAS_METAL_BACKEND
        std::string pending_metal_capture;
#endif
        while (!g_stop.load(std::memory_order_relaxed) &&
               !worker_done.load(std::memory_order_acquire)) {
            const auto now = std::chrono::steady_clock::now();
            const bool timer_due =
                capture_every_sec > 0 &&
                std::chrono::duration_cast<std::chrono::seconds>(now - last_capture).count() >=
                    static_cast<long long>(capture_every_sec);
            const auto requested_captures = g_capture_requests.load(std::memory_order_relaxed);
            if (requested_captures != capture_requests_handled || timer_due) {
                capture_requests_handled = requested_captures;
                last_capture = now;
                ++captures_taken;
                const std::string out_path =
                    capture_prefix + "_" + std::to_string(captures_taken) + ".png";
#ifdef ARMGT_HAS_SHADGT_RENDERER
                if (shadgt_engine) {
                    shadgt_engine->CaptureFramePng(out_path);
                    std::printf("[armgt-daemon] Queued GPU framebuffer capture -> %s\n",
                                out_path.c_str());
                    std::fflush(stdout);
                }
#endif
#ifdef ARMGT_HAS_METAL_BACKEND
                if (metal_backend) {
                    pending_metal_capture = out_path;
                    if (!capture_every_sec) metal_backend->RequestFrameCapture();
                }
#endif
            }
#ifdef ARMGT_HAS_METAL_BACKEND
            if (!pending_metal_capture.empty()) {
                if (!metal_backend->FrameCapturePending()) {
                    if (metal_backend->CaptureFramePng(pending_metal_capture)) {
                        std::printf("[armgt-daemon] Saved Direct Metal capture -> %s\n", pending_metal_capture.c_str());
                        std::fflush(stdout);
                    }
                    pending_metal_capture.clear();
                } else if (now - last_capture > std::chrono::seconds(2)) {
                    pending_metal_capture.clear();
                }
            }
#endif
#ifdef ARMGT_HAS_SHADGT_RENDERER
            if (shadgt_engine) {
                shadgt_engine->PumpEventsOnce();
                if (!shadgt_engine->IsWindowOpen()) {
                    g_stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
#endif
#ifdef ARMGT_HAS_METAL_BACKEND
            if (metal_backend) {
                metal_backend->PumpEventsOnce();
                if (!metal_backend->IsWindowOpen()) {
                    g_stop.store(true, std::memory_order_relaxed);
                    break;
                }
                constexpr armgt::PadInput neutral{0, {128, 128, 128, 128}, 0, 0, {}};
#ifdef ARMGT_HAS_SHADGT_RECOMPILER
                metal_pad.Poll(live_input_path, live_input_only ? neutral : metal_backend->ReadHostPadInput(),
                               publish_pad);
#else
                const auto host_pad = metal_backend->ReadHostPadInput();
                static auto last_metal_pad = neutral;
                if (last_metal_pad != host_pad && bridge.EmitGuestPadInput(host_pad)) {
                    last_metal_pad = host_pad;
                }
#endif
#ifdef ARMGT_HAS_SHADGT_RECOMPILER
                const bool host_controller = !live_input_only; // Scripted runs stay deterministic.
#else
                const bool host_controller = true;
#endif
                if (host_controller) {
                    const auto feedback = bridge.ReadPadFeedback();
                    static std::optional<armgt::PadMotion> sent_motion;
                    const auto motion = metal_backend->ReadHostPadMotion(feedback.orientation_resets);
                    if (motion && motion != sent_motion && bridge.TryEmitGuestPadMotion(*motion)) {
                        sent_motion = motion;
                    }
                    metal_backend->ApplyHostPadFeedback(feedback);
                }
            }
#endif
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        g_stop.store(true, std::memory_order_relaxed);
        if (bridge_thread.joinable()) {
            bridge_thread.join();
        }
    }

    const auto stats = bridge.Snapshot();
    std::printf("[armgt-daemon] Stopped: backend=%s cmds=%llu submits=%llu flips=%llu draws=%llu dispatches=%llu "
                "faults=%llu (clean=%llu gpu_dl=%llu) vk_submits=%llu\n",
                cfg.backend.c_str(),
                static_cast<unsigned long long>(stats.commands_processed),
                static_cast<unsigned long long>(stats.submit_calls),
                static_cast<unsigned long long>(stats.flip_calls),
                static_cast<unsigned long long>(stats.pm4_draws),
                static_cast<unsigned long long>(stats.pm4_dispatches),
                static_cast<unsigned long long>(stats.fault_rpcs),
                static_cast<unsigned long long>(stats.fault_clean_hits),
                static_cast<unsigned long long>(stats.fault_gpu_downloads),
                static_cast<unsigned long long>(stats.vk_submits));
#ifdef ARMGT_HAS_SHADGT_RENDERER
    if (shadgt_engine) {
        shadgt_engine->Shutdown();
    }
#endif
#ifdef ARMGT_HAS_METAL_BACKEND
    if (metal_backend) {
        const auto mt = metal_backend->GetTelemetry();
        const auto err = metal_backend->LastError();
        std::printf("[armgt-metal] Summary: cmdbufs=%llu presented=%llu compiles=%llu "
                    "decoded_draws=%llu tess_draws=%llu geometry_draws=%llu compute_dispatches=%llu scanouts=%llu "
                    "ace_batches=%llu ace_independent=%llu ace_barriers=%llu ace_failed=%llu "
                    "compute_mips_merged=%llu compute_recovered=%llu rejected=%llu last_error=\"%s\"\n",
                    static_cast<unsigned long long>(mt.command_buffers_submitted),
                    static_cast<unsigned long long>(mt.frames_presented),
                    static_cast<unsigned long long>(mt.spirv_to_msl_compiles),
                    static_cast<unsigned long long>(mt.graphics_draws_decoded),
                    static_cast<unsigned long long>(mt.tessellation_draws_encoded),
                    static_cast<unsigned long long>(mt.geometry_draws_encoded),
                    static_cast<unsigned long long>(mt.compute_dispatches_encoded),
                    static_cast<unsigned long long>(mt.graphics_scanouts_completed),
                    static_cast<unsigned long long>(mt.ace_batches_submitted),
                    static_cast<unsigned long long>(mt.ace_independent_dispatches),
                    static_cast<unsigned long long>(mt.ace_dispatch_barriers),
                    static_cast<unsigned long long>(mt.ace_queues_failed),
                    static_cast<unsigned long long>(mt.compute_mips_merged),
                    static_cast<unsigned long long>(mt.compute_inputs_recovered),
                    static_cast<unsigned long long>(mt.graphics_submissions_rejected),
                    err.c_str());
        std::fflush(stdout);
        metal_backend->Shutdown();
    }
#endif
    bridge.Stop();
    armgt::TimelineClose();
    return 0;
}
