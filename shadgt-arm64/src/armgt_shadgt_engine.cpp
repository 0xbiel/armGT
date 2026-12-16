// Native arm64 shadGT rendering engine wrapper for armgt-daemon.
// Instantiates WindowSDL + Vulkan::Presenter + AmdGpu::Liverpool + VideoOutDriver natively on macOS.

#include "armgt/shadgt_engine.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/srt_walker_arm64.hpp"

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_video.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "common/elf_info.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "common/singleton.h"
#include "core/emulator_settings.h"
#include "core/libraries/kernel/equeue.h"
#include "core/libraries/system/systemservice.h"
#include "core/libraries/videoout/driver.h"
#include "core/memory.h"
#include "core/platform.h"
#include "core/user_settings.h"
#include "emulator.h"
#include "imgui/renderer/imgui_core.h"
#include "input/controller.h"
#include "sdl_window.h"
#include "armgt/live_pad_publisher.hpp"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/renderdoc.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_presenter.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"

Frontend::WindowSDL* g_window = nullptr;
std::unique_ptr<Vulkan::Presenter> presenter;
std::unique_ptr<AmdGpu::Liverpool> liverpool;

namespace Libraries::SystemService {
void NoteGameDrew();
}

namespace armgt {

void SetHostBridgeCallbacks(const HostBridgeCallbacks& callbacks, const std::string& game_dir);
void SetRendererStatus(SDL_Window* window, const char* text, bool display_now = false);

namespace {
constexpr std::int64_t kIrqForwardEq = -1;
constexpr std::int64_t kFlipForwardEq = -2;
constexpr std::int64_t kVblankForwardEq = -3;
constexpr std::uint32_t kScratchBackingSlot = kMaxBackingRegions - 1;

std::atomic<GuestMemoryMap*> g_srt_memory_map{nullptr};

bool ArmGtSrtSafeRead(std::uint64_t vaddr, void* dst, std::size_t size) noexcept {
    if (auto* map = g_srt_memory_map.load(std::memory_order_acquire)) {
        return map->ReadNonFaulting(vaddr, dst, size, nullptr);
    }
    return false;
}

struct ComputeRingDesc {
    bool mapped = false;
    std::uint32_t pipe_id = 0;
    std::uint32_t queue_id = 0;
    std::uint64_t ring_base = 0;
    std::uint64_t read_ptr_addr = 0;
    std::uint32_t ring_size_dw = 0;
    std::uint32_t last_offs_dw = 0;
};

} // namespace

struct ShadGtEngine::Impl {
    ShadGtEngineConfig config;
    HostBridgeCallbacks callbacks;
    std::unique_ptr<Core::Emulator> emulator;
    std::unique_ptr<Frontend::WindowSDL> window;
    std::unique_ptr<Libraries::VideoOut::VideoOutDriver> video_out;
    std::array<ComputeRingDesc, AmdGpu::Liverpool::NumComputeRings> compute_rings{};
    std::array<u32, AmdGpu::Liverpool::NumComputeRings> dummy_asc_read_ptrs{};
    std::string last_error;
    bool initialized = false;
    std::mutex submit_mutex;
    LivePadPublisher pad_publisher;
    std::string renderer_status;
    std::string guest_frame_rate;
    std::chrono::steady_clock::time_point last_flip_sample = std::chrono::steady_clock::now();
    std::uint64_t sampled_flips = 0;

    void PublishInput();
    void UpdateRendererStatus();
};

ShadGtEngine::ShadGtEngine() : impl_(new Impl()) {}

ShadGtEngine::~ShadGtEngine() {
    Shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool ShadGtEngine::Initialize(const ShadGtEngineConfig& config,
                              const HostBridgeCallbacks& callbacks) {
    if (impl_->initialized) {
        return true;
    }
    impl_->config = config;
    impl_->callbacks = callbacks;

    try {
        // Wrap on_equeue_trigger so Flip completions also clear the shared 1:1 VO buffer label
        // (at kSharedVoLabelBase) before notifying the guest over the reverse ring.
        HostBridgeCallbacks wrapped_cb = callbacks;
        wrapped_cb.on_equeue_trigger = [this, orig = callbacks.on_equeue_trigger](
                                           std::int64_t eq, std::uint64_t ident, std::int16_t filter,
                                           std::uint64_t trigger_data) -> bool {
            if (eq == kFlipForwardEq && impl_->video_out) {
                const std::uint64_t label_base =
                    impl_->callbacks.memory_map
                        ? impl_->callbacks.memory_map->SlotGuestBase(kScratchBackingSlot)
                        : 0;
                if (auto* port = impl_->video_out->GetPort(1); port && label_base != 0) {
                    std::uint64_t zero = 0;
                    for (std::size_t i = 0; i < port->buffer_labels.size(); ++i) {
                        if (port->buffer_labels[i] == 0) {
                            impl_->callbacks.memory_map->WriteDirect(
                                label_base + i * sizeof(std::uint64_t), &zero, sizeof(zero));
                        }
                    }
                    struct SharedFlipHeader {
                        std::uint64_t flip_count;
                        std::int64_t flip_arg;
                        std::int32_t current_buffer;
                        std::int32_t flip_pending_num;
                    } hdr{};
                    {
                        std::unique_lock lock{port->port_mutex};
                        hdr.flip_count = port->flip_status.count;
                        hdr.flip_arg = port->flip_status.flip_arg;
                        hdr.current_buffer = port->flip_status.current_buffer;
                        hdr.flip_pending_num = port->flip_status.flip_pending_num;
                    }
                    impl_->callbacks.memory_map->WriteDirect(label_base + 0x100, &hdr,
                                                             sizeof(hdr));
                }
            }
            return orig ? orig(eq, ident, filter, trigger_data) : true;
        };
        SetHostBridgeCallbacks(wrapped_cb, config.game_dir);

        // Wire our native arm64 SRT walker's safe memory reader to GuestMemoryMap::ReadNonFaulting.
        g_srt_memory_map.store(callbacks.memory_map, std::memory_order_release);
        if (callbacks.memory_map) {
            SetSrtSafeMemoryReader(&ArmGtSrtSafeRead);
        } else {
            SetSrtSafeMemoryReader(nullptr);
        }

        // MoltenVK on Apple Silicon requires shadGT's software buffer robustness / null descriptor path.
        setenv("RYGT7_EXPERIMENTAL_MOLTENVK", "1", 0);

        // Configure user directory for shader cache / logs if provided.
        if (!config.user_dir.empty()) {
            const std::filesystem::path udir(config.user_dir);
            std::filesystem::create_directories(udir);
            std::filesystem::create_directories(udir / "log");
            const auto users_json = udir / "users.json";
            if (!std::filesystem::exists(users_json)) {
                std::ofstream out(users_json);
                out << R"({"Users":{"commit_hash":"armgt","user":[{"np_age":30,"np_country":"us","np_date_of_birth":"1994-01-01","np_language":"en","player_index":1,"shadnet_email":"","shadnet_enabled":false,"shadnet_npid":"","shadnet_password":"","shadnet_token":"","user_color":1,"user_id":1000,"user_name":"armGT"}]}})";
            }
            Common::FS::SetUserPath(Common::FS::PathType::UserDir, udir);
            using namespace Common::FS;
            for (const auto& [type, name] :
                 {std::pair{PathType::CustomConfigs, CUSTOM_CONFIGS},
                  std::pair{PathType::ShaderDir, SHADER_DIR},
                  std::pair{PathType::CacheDir, CACHE_DIR},
                  std::pair{PathType::LogDir, LOG_DIR}}) {
                const auto path = udir / name;
                std::filesystem::create_directories(path);
                SetUserPath(type, path);
            }
        }

        Common::Log::Setup("armgt_shadgt.log");

        EmulatorSettings.Load();
        impl_->emulator = std::make_unique<Core::Emulator>();
        EmulatorSettings.Load(std::string(Common::ElfInfo::Instance().GameSerial()));
        Common::Log::UpdateLogLevels(EmulatorSettings.GetLogFilter());
        EmulatorSettings.SetWindowWidth(config.window_width);
        EmulatorSettings.SetWindowHeight(config.window_height);
        EmulatorSettings.SetShowSplash(false);
        UserSettings.Load();

        auto* controllers = Common::Singleton<Input::GameControllers>::Instance();
        impl_->window = std::make_unique<Frontend::WindowSDL>(
            static_cast<s32>(config.window_width), static_cast<s32>(config.window_height),
            controllers, config.window_title);
        g_window = impl_->window.get();
        impl_->renderer_status = EmulatorSettings.IsPipelineCacheEnabled()
                                     ? "Loading shader cache…"
                                     : "Initializing renderer…";
        SetRendererStatus(g_window->GetSDLWindow(), impl_->renderer_status.c_str(), true);

        // Bring up native arm64 AmdGpu::Liverpool + Vulkan::Presenter (MoltenVK Metal swapchain).
        liverpool = std::make_unique<AmdGpu::Liverpool>();
        presenter = std::make_unique<Vulkan::Presenter>(*impl_->window, liverpool.get());

        // Forward Liverpool hardware IRQs (GfxEop, GfxFlip, GpuIdle, Compute0..6RelMem) back
        // to the Win64 guest proxy over the reverse ring (eq = kIrqForwardEq).
        auto* irqc = Platform::IrqC::Instance();
        const Platform::InterruptId forwarded_irqs[] = {
            Platform::InterruptId::Compute0RelMem, Platform::InterruptId::Compute1RelMem,
            Platform::InterruptId::Compute2RelMem, Platform::InterruptId::Compute3RelMem,
            Platform::InterruptId::Compute4RelMem, Platform::InterruptId::Compute5RelMem,
            Platform::InterruptId::Compute6RelMem, Platform::InterruptId::GfxEop,
            Platform::InterruptId::GfxFlip,        Platform::InterruptId::GpuIdle,
        };
        for (const auto irq : forwarded_irqs) {
            irqc->Register(
                irq,
                [this](Platform::InterruptId signaled) {
                    if (impl_->callbacks.on_equeue_trigger) {
                        impl_->callbacks.on_equeue_trigger(
                            kIrqForwardEq, static_cast<std::uint64_t>(signaled), 0, 0);
                    }
                },
                this);
        }

        // Start VideoOutDriver (present thread draws splash / flipped frames).
        impl_->video_out = std::make_unique<Libraries::VideoOut::VideoOutDriver>(
            config.window_width, config.window_height);

        impl_->window->InitTimers();
        impl_->initialized = true;
        LOG_INFO(Render_Vulkan, "armGT native arm64 ShadGtEngine initialized ({}x{})",
                 config.window_width, config.window_height);
        return true;
    } catch (const std::exception& e) {
        impl_->last_error = e.what();
        return false;
    }
}

void ShadGtEngine::PumpEventsOnce() {
    if (!impl_->initialized || !impl_->window) {
        return;
    }
    SDL_PumpEvents();
    SDL_Event pending{};
    for (int i = 0; i < 64 && impl_->window->IsOpen() &&
                    SDL_PeepEvents(&pending, 1, SDL_PEEKEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST) == 1;
         ++i) {
        impl_->window->WaitEvent();
    }
    impl_->UpdateRendererStatus();
    impl_->PublishInput();
}

void ShadGtEngine::Impl::UpdateRendererStatus() {
    const auto now = std::chrono::steady_clock::now();
    const std::chrono::duration<double> elapsed = now - last_flip_sample;
    if (elapsed.count() >= 1.0) {
        auto* port = video_out->GetPort(1);
        std::uint64_t flips;
        {
            std::scoped_lock lock{port->port_mutex};
            flips = port->flip_status.count;
        }
        if (flips != 0 && flips >= sampled_flips) {
            const double fps = static_cast<double>(flips - sampled_flips) / elapsed.count();
            guest_frame_rate = fmt::format("GT7 {:.1f} FPS", fps);
        }
        sampled_flips = flips;
        last_flip_sample = now;
    }

    const auto precompile = Vulkan::GetPrecompileProgress();
    std::string status;
    if (precompile.active) {
        status = fmt::format("Compiling shaders… {}/{} cached pipelines", precompile.done,
                             precompile.total);
    } else if (Vulkan::PipelineBuildsRunning() != 0) {
        status = "Compiling shaders…";
    }
    if (!status.empty() && !guest_frame_rate.empty()) status += "  ·  ";
    status += guest_frame_rate;
    if (status != renderer_status) {
        renderer_status = std::move(status);
        SetRendererStatus(window->GetSDLWindow(), renderer_status.c_str());
    }
}

void ShadGtEngine::Impl::PublishInput() {
    if (!callbacks.on_pad_input) return;

    const auto state = (*Common::Singleton<Input::GameControllers>::Instance())[0]->ReadState();
    const auto axis = [&state](std::size_t index) {
        return static_cast<std::uint8_t>(std::clamp(state.axes[index], 0, 255));
    };
    PadInput pad{static_cast<std::uint32_t>(state.buttonsState),
                 {axis(0), axis(1), axis(2), axis(3)}, axis(4), axis(5), {}};
    pad_publisher.Poll(config.live_input_path, pad, callbacks.on_pad_input);
}

bool ShadGtEngine::IsWindowOpen() const {
    return impl_->initialized && impl_->window && impl_->window->IsOpen();
}

void ShadGtEngine::Shutdown() {
    if (!impl_ || !impl_->initialized) {
        return;
    }
    impl_->initialized = false;
    SetSrtSafeMemoryReader(nullptr);

    auto* irqc = Platform::IrqC::Instance();
    const Platform::InterruptId forwarded_irqs[] = {
        Platform::InterruptId::Compute0RelMem, Platform::InterruptId::Compute1RelMem,
        Platform::InterruptId::Compute2RelMem, Platform::InterruptId::Compute3RelMem,
        Platform::InterruptId::Compute4RelMem, Platform::InterruptId::Compute5RelMem,
        Platform::InterruptId::Compute6RelMem, Platform::InterruptId::GfxEop,
        Platform::InterruptId::GfxFlip,        Platform::InterruptId::GpuIdle,
    };
    for (const auto irq : forwarded_irqs) {
        irqc->Unregister(irq, this);
    }

    impl_->video_out.reset();
    if (liverpool) {
        liverpool->WaitGpuIdle();
    }
    if (ImGui::GetCurrentContext()) {
        ImGui::DestroyPlatformWindows();
    }
    presenter.reset();
    liverpool.reset();
    g_window = nullptr;
    impl_->window.reset();
    impl_->emulator.reset();
}

void ShadGtEngine::SubmitGfx(const std::uint32_t* dcb_ptr, std::uint32_t dcb_dwords,
                             const std::uint32_t* ccb_ptr, std::uint32_t ccb_dwords) {
    if (!impl_->initialized || !liverpool) {
        return;
    }
    Libraries::SystemService::NoteGameDrew();
    std::scoped_lock lk{impl_->submit_mutex};
    std::span<const u32> dcb(dcb_ptr, dcb_dwords);
    std::span<const u32> ccb(ccb_ptr, ccb_dwords);
    liverpool->SubmitGfx(dcb, ccb);
}

void ShadGtEngine::SubmitDone() {
    if (!impl_->initialized || !liverpool) {
        return;
    }
    std::scoped_lock lk{impl_->submit_mutex};
    liverpool->SubmitDone();
}

void ShadGtEngine::MapComputeQueue(std::uint32_t pipe_id, std::uint32_t queue_id,
                                   std::uint64_t ring_base, std::uint64_t read_ptr_addr,
                                   std::uint32_t ring_size_dw) {
    if (!impl_->initialized || !liverpool) {
        return;
    }
    std::scoped_lock lk{impl_->submit_mutex};
    const std::uint32_t vqid = queue_id;
    if (vqid >= impl_->compute_rings.size()) {
        return;
    }
    auto& r = impl_->compute_rings[vqid];
    r.mapped = true;
    r.pipe_id = pipe_id;
    r.queue_id = queue_id;
    r.ring_base = ring_base;
    r.read_ptr_addr = read_ptr_addr;
    r.ring_size_dw = ring_size_dw;
    r.last_offs_dw = 0;

    u32* host_read_ptr = &impl_->dummy_asc_read_ptrs[vqid];
    if (read_ptr_addr != 0 && impl_->callbacks.memory_map) {
        if (auto* p = impl_->callbacks.memory_map->Translate(read_ptr_addr, sizeof(u32))) {
            host_read_ptr = reinterpret_cast<u32*>(p);
        }
    }
    *host_read_ptr = 0;

    // Ensure liverpool->asc_queues has an allocated slot at {vqid} matching guest gnmdriver.cpp.
    while (!liverpool->asc_queues.IsAllocated(Common::SlotId{vqid})) {
        liverpool->asc_queues.Insert(static_cast<VAddr>(0), &impl_->dummy_asc_read_ptrs[0], 1u, 0u);
    }
    auto& q = liverpool->asc_queues[Common::SlotId{vqid}];
    q.map_addr = static_cast<VAddr>(ring_base);
    q.read_addr = host_read_ptr;
    q.ring_size_dw = ring_size_dw;
    q.pipe_id = pipe_id;
    q.fragments = {};
}

void ShadGtEngine::UnmapComputeQueue(std::uint32_t vqueue_id) {
    if (!impl_->initialized || !liverpool || vqueue_id == 0 ||
        vqueue_id > impl_->compute_rings.size()) return;
    std::scoped_lock lk{impl_->submit_mutex};
    auto& ring = impl_->compute_rings[vqueue_id - 1];
    if (!ring.mapped) return;
    ring.mapped = false;
}

void ShadGtEngine::SubmitAsc(std::uint32_t vqueue_id, const std::uint32_t* acb_ptr,
                             std::uint32_t acb_dwords) {
    if (!impl_->initialized || !liverpool || !acb_ptr || acb_dwords == 0 ||
        vqueue_id == 0 || vqueue_id > impl_->compute_rings.size()) return;
    std::scoped_lock lk{impl_->submit_mutex};
    auto& ring = impl_->compute_rings[vqueue_id - 1];
    if (!ring.mapped || !ring.ring_size_dw || acb_dwords > ring.ring_size_dw) return;
    liverpool->SubmitAsc(vqueue_id, std::span<const u32>(acb_ptr, acb_dwords));
    ring.last_offs_dw = (ring.last_offs_dw + acb_dwords) % ring.ring_size_dw;
}

void ShadGtEngine::DingDong(std::uint32_t vqueue_id, std::uint32_t next_offs_dw) {
    if (!impl_->initialized || !liverpool || !impl_->callbacks.memory_map || vqueue_id == 0 ||
        vqueue_id > impl_->compute_rings.size()) return;
    std::scoped_lock lk{impl_->submit_mutex};
    auto& r = impl_->compute_rings[vqueue_id - 1];
    if (!r.mapped || !r.ring_base || !r.ring_size_dw || next_offs_dw > r.ring_size_dw ||
        next_offs_dw == r.last_offs_dw) return;
    const auto* base = impl_->callbacks.memory_map->TranslateConst(
        r.ring_base, static_cast<std::size_t>(r.ring_size_dw) * sizeof(u32));
    if (!base) return;
    const auto* ring = reinterpret_cast<const u32*>(base);
    // Liverpool retains the spans while asynchronously consuming them.
    if (next_offs_dw < r.last_offs_dw) {
        if (r.last_offs_dw < r.ring_size_dw) {
            liverpool->SubmitAsc(vqueue_id, {ring + r.last_offs_dw, r.ring_size_dw - r.last_offs_dw});
        }
        if (next_offs_dw) liverpool->SubmitAsc(vqueue_id, {ring, next_offs_dw});
    } else {
        liverpool->SubmitAsc(vqueue_id, {ring + r.last_offs_dw, next_offs_dw - r.last_offs_dw});
    }
    r.last_offs_dw = next_offs_dw;
}

int ShadGtEngine::VideoOutOpen() {
    if (!impl_->initialized || !impl_->video_out) {
        return -1;
    }
    const int handle = impl_->video_out->Open(nullptr);
    if (handle > 0) {
        if (auto* port = impl_->video_out->GetPort(handle)) {
            std::scoped_lock lk{port->vo_mutex};
            port->flip_events.push_back(static_cast<Libraries::Kernel::OrbisKernelEqueue>(kFlipForwardEq));
            port->vblank_events.push_back(static_cast<Libraries::Kernel::OrbisKernelEqueue>(kVblankForwardEq));
        }
    }
    return handle;
}

int ShadGtEngine::VideoOutRegisterBuffers(int handle, int start_index,
                                          const std::uint64_t* addresses, int buffer_num,
                                          std::uint32_t width, std::uint32_t height,
                                          std::uint32_t pitch, std::uint32_t pixel_format,
                                          std::uint32_t tiling_mode) {
    if (!impl_->initialized || !impl_->video_out || !addresses || buffer_num <= 0) {
        return -1;
    }
    auto* port = impl_->video_out->GetPort(handle);
    if (!port) {
        return -1;
    }
    Libraries::VideoOut::BufferAttribute attr{};
    attr.pixel_format = static_cast<Libraries::VideoOut::PixelFormat>(pixel_format);
    attr.tiling_mode = static_cast<Libraries::VideoOut::TilingMode>(tiling_mode);
    attr.width = width;
    attr.height = height;
    attr.pitch_in_pixel = pitch;

    std::vector<void*> ptrs(static_cast<std::size_t>(buffer_num));
    for (int i = 0; i < buffer_num; ++i) {
        ptrs[static_cast<std::size_t>(i)] = reinterpret_cast<void*>(addresses[i]);
    }
    return impl_->video_out->RegisterBuffers(port, start_index, ptrs.data(), buffer_num, &attr);
}

bool ShadGtEngine::VideoOutSubmitFlip(int handle, int buffer_index, std::int64_t flip_arg,
                                      bool /*is_eop*/) {
    if (!impl_->initialized || !impl_->video_out) {
        return false;
    }
    auto* port = impl_->video_out->GetPort(handle);
    if (!port) {
        return false;
    }
    // Always marshal SubmitFlipInternal onto Liverpool's GPU command thread (is_eop = false)
    // because VideoOutSubmitFlip is invoked from RendererBridge's worker thread.
    return impl_->video_out->SubmitFlip(port, buffer_index, flip_arg, false);
}

void ShadGtEngine::HandleGuestFault(std::uint64_t guest_vaddr, std::uint64_t size, bool is_write) {
    if (!impl_->initialized) {
        return;
    }
    if (auto* rasterizer = Core::Memory::Instance()->GetRasterizer()) {
        if (is_write) {
            rasterizer->InvalidateMemory(static_cast<VAddr>(guest_vaddr), size);
        } else {
            rasterizer->ReadMemory(static_cast<VAddr>(guest_vaddr), size);
        }
    }
}

void ShadGtEngine::NotifyMapMemory(std::uint64_t guest_vaddr, std::uint64_t size) {
    if (!impl_->initialized) {
        return;
    }
    if (auto* rasterizer = Core::Memory::Instance()->GetRasterizer()) {
        rasterizer->MapMemory(static_cast<VAddr>(guest_vaddr), size);
        rasterizer->RegisterMemory(static_cast<VAddr>(guest_vaddr), size);
    }
}

void ShadGtEngine::NotifyUnmapMemory(std::uint64_t guest_vaddr, std::uint64_t size) {
    if (!impl_->initialized) {
        return;
    }
    if (auto* rasterizer = Core::Memory::Instance()->GetRasterizer()) {
        rasterizer->UnmapMemory(static_cast<VAddr>(guest_vaddr), size);
    }
}

void ShadGtEngine::NotifyProtectionChanged(std::uint64_t guest_vaddr, std::uint64_t size) {
    if (!impl_->initialized) {
        return;
    }
    if (auto* rasterizer = Core::Memory::Instance()->GetRasterizer()) {
        rasterizer->GetPageManager().ReapplyProtection(static_cast<VAddr>(guest_vaddr), size);
    }
}

bool ShadGtEngine::CaptureFramePng(const std::string& out_png_path) {
    if (!impl_->initialized || out_png_path.empty()) {
        return false;
    }
    VideoCore::RequestScreenshotToPath(std::filesystem::path(out_png_path));
    return true;
}

std::string ShadGtEngine::LastError() const {
    return impl_ ? impl_->last_error : std::string{};
}

} // namespace armgt
