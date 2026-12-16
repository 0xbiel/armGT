#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace armgt {

class GuestMemoryMap;
struct PadInput;

// Callbacks installed by RendererBridge so native arm64 shadGT forwards
// guest page-protection changes, equeue interrupts, and non-UMA writebacks
// back over the reverse shared-memory ring to the x86-64 guest process.
struct HostBridgeCallbacks {
    GuestMemoryMap* memory_map = nullptr;
    std::function<void(std::uint64_t vaddr, std::uint64_t size, std::uint32_t perms)> on_protect;
    std::function<bool(std::int64_t eq, std::uint64_t ident, std::int16_t filter, std::uint16_t flags,
                       std::uint32_t fflags, std::int64_t data, std::uint64_t udata, int mode, int triggered)>
        on_equeue_add;
    std::function<bool(std::int64_t eq, std::uint64_t ident, std::int16_t filter, std::uint64_t trigger_data)>
        on_equeue_trigger;
    std::function<bool(std::int64_t eq, std::uint64_t ident, std::int16_t filter)> on_equeue_remove;
    std::function<bool(std::uint64_t vaddr, const void* data, std::uint64_t size)> on_writeback;
    std::function<bool(const PadInput& input)> on_pad_input;
    std::int32_t sdk_version = 0x09008000;
};

struct ShadGtEngineConfig {
    std::uint32_t window_width = 1280;
    std::uint32_t window_height = 720;
    std::string window_title = "armGT - Gran Turismo 7 (Native arm64)";
    std::string game_dir;        // e.g. /Volumes/SSD/gt7/.../stage/app0
    std::string user_dir;        // e.g. /Volumes/SSD/gt7/.../stage/user
    std::string moltenvk_path;   // e.g. .../libMoltenVK.dylib
    std::string live_input_path;
    bool headless_smoke = false; // true: initialize window + presenter + Liverpool, run smoke frames, exit
};

// Native arm64 shadGT rendering engine (WindowSDL + Vulkan::Presenter + AmdGpu::Liverpool + VideoOut).
// MUST be initialized on the macOS main thread (Cocoa/AppKit requirement for SDL3 Metal window).
class ShadGtEngine {
public:
    ShadGtEngine();
    ~ShadGtEngine();

    ShadGtEngine(const ShadGtEngine&) = delete;
    ShadGtEngine& operator=(const ShadGtEngine&) = delete;

    bool Initialize(const ShadGtEngineConfig& config, const HostBridgeCallbacks& callbacks);
    void PumpEventsOnce();
    bool IsWindowOpen() const;
    void Shutdown();

    // GPU command submission (called from RendererBridge worker thread).
    void SubmitGfx(const std::uint32_t* dcb_ptr, std::uint32_t dcb_dwords,
                   const std::uint32_t* ccb_ptr, std::uint32_t ccb_dwords);
    void SubmitDone();
    void MapComputeQueue(std::uint32_t pipe_id, std::uint32_t queue_id, std::uint64_t ring_base,
                         std::uint64_t read_ptr_addr, std::uint32_t ring_size_dw);
    void UnmapComputeQueue(std::uint32_t vqueue_id);
    void DingDong(std::uint32_t vqueue_id, std::uint32_t next_offs_dw);
    void SubmitAsc(std::uint32_t vqueue_id, const std::uint32_t* acb_ptr, std::uint32_t acb_dwords);

    // VideoOut operations.
    int VideoOutOpen();
    int VideoOutRegisterBuffers(int handle, int start_index, const std::uint64_t* addresses,
                                int buffer_num, std::uint32_t width, std::uint32_t height,
                                std::uint32_t pitch, std::uint32_t pixel_format,
                                std::uint32_t tiling_mode);
    bool VideoOutSubmitFlip(int handle, int buffer_index, std::int64_t flip_arg, bool is_eop);

    // Guest fault & memory-map coherency.
    void HandleGuestFault(std::uint64_t guest_vaddr, std::uint64_t size, bool is_write);
    void NotifyMapMemory(std::uint64_t guest_vaddr, std::uint64_t size);
    void NotifyUnmapMemory(std::uint64_t guest_vaddr, std::uint64_t size);
    void NotifyProtectionChanged(std::uint64_t guest_vaddr, std::uint64_t size);

    // Renders a presentable frame (splash or current framebuffer) and saves a PNG screenshot if requested.
    bool CaptureFramePng(const std::string& out_png_path);

    std::string LastError() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace armgt
