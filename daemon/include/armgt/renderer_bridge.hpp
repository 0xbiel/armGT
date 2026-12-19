#pragma once

#include "armgt/guest_memory_map.hpp"
#include "armgt/protocol.hpp"
#ifdef ARMGT_HAS_LEGACY_VULKAN
#include "armgt/vulkan_context.hpp"
#endif

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>

namespace armgt {

// Abstract renderer target implemented by ShadGtEngine (--backend moltenvk) or
// DirectMetalBackend (--backend metal). Null in --backend headless mode.
struct IRendererTarget {
    virtual ~IRendererTarget() = default;
    virtual void SubmitGfx(const std::uint32_t* dcb_ptr, std::uint32_t dcb_dwords,
                           const std::uint32_t* ccb_ptr, std::uint32_t ccb_dwords) = 0;
    virtual void SubmitGfxAt(std::uint64_t /*dcb_gpu_addr*/, const std::uint32_t* dcb_ptr,
                             std::uint32_t dcb_dwords, const std::uint32_t* ccb_ptr,
                             std::uint32_t ccb_dwords, GraphicsSubmissionMode) {
        SubmitGfx(dcb_ptr, dcb_dwords, ccb_ptr, ccb_dwords);
    }
    virtual GraphicsSubmissionMode PrepareGraphicsIngress(std::span<const CmdBufDesc>, bool) {
        SynchronizeGuestMemory();
        return GraphicsSubmissionMode::Synchronous;
    }
    virtual void SubmitDone() = 0;
    virtual bool SubmissionIdle() const { return true; }
    virtual bool HasInFlightWork() const { return !SubmissionIdle(); }
    virtual std::uint32_t IdleWaitReasonMask() const { return 0; }
    virtual void SetCompletionWakeCallback(std::function<void()> /*cb*/) {}
    virtual void SynchronizeGuestMemory() {}
    virtual void SynchronizeGuestMemoryRange(std::uint64_t /*address*/, std::uint64_t /*size*/,
                                             bool /*is_new_map*/ = false) {
        SynchronizeGuestMemory();
    }
    virtual bool PollCompletions() { return false; }
    virtual void SetDeferComputeFlush(bool) {}
    virtual void MapComputeQueue(std::uint32_t pipe_id, std::uint32_t queue_id,
                                 std::uint64_t ring_base, std::uint64_t read_ptr_addr,
                                 std::uint32_t ring_size_dw) = 0;
    virtual void UnmapComputeQueue(std::uint32_t vqueue_id) = 0;
    virtual void DingDong(std::uint32_t vqueue_id, std::uint32_t next_offs_dw) = 0;
    virtual void SubmitAsc(std::uint32_t, const std::uint32_t*, std::uint32_t, std::uint64_t) {}
    virtual int VideoOutOpen() = 0;
    virtual int VideoOutRegisterBuffers(int handle, int start_index,
                                        const std::uint64_t* addresses, int buffer_num,
                                        std::uint32_t width, std::uint32_t height,
                                        std::uint32_t pitch, std::uint32_t pixel_format,
                                        std::uint32_t tiling_mode) = 0;
    virtual bool VideoOutSubmitFlip(int handle, int buffer_index, std::int64_t flip_arg,
                                    bool is_eop) = 0;
    virtual std::optional<Status> QueueVideoOutFlip(const VideoOutFlipPayload&) { return std::nullopt; }
    virtual void HandleGuestFault(std::uint64_t guest_vaddr, std::uint64_t size,
                                  bool is_write) = 0;
    virtual void NotifyMapMemory(std::uint64_t, std::uint64_t) {}
    virtual void NotifyUnmapMemory(std::uint64_t, std::uint64_t) {}
    virtual void NotifyProtectionChanged(std::uint64_t, std::uint64_t) {}
};

struct DaemonConfig {
    std::string shm_path;
    std::string backend = "headless"; // "headless", "moltenvk", or "metal"
    std::string game_dir;
    std::string user_dir;
    std::uint32_t window_width = 1280;
    std::uint32_t window_height = 720;
    std::uint64_t max_ops = 0; // 0 = run until ShutdownDaemon or signal
#ifdef ARMGT_HAS_LEGACY_VULKAN
    std::string moltenvk_path;
    bool enable_vulkan = true;
#endif
};

// Core native arm64 renderer bridge: consumes commands from SharedSessionLayout,
// reads PM4 command buffers zero-copy from GuestMemoryMap, tracks GPU page ownership,
// pushes reverse notifications (Protect, Equeue, WriteBack) back to the guest, and
// drives either native arm64 shadGT (MoltenVK) or Direct Metal.
class RendererBridge {
public:
    RendererBridge() = default;
    ~RendererBridge();

    void SetTarget(IRendererTarget* target) noexcept { target_ = target; }

    Status Start(const DaemonConfig& config);
    void RunLoop(std::atomic<bool>& stop_flag);
    void Stop();

    // Reverse daemon -> guest notification emitters (thread-safe).
    bool EmitGuestProtect(std::uint64_t guest_vaddr, std::uint64_t size_bytes, std::uint32_t perms);
    std::uint64_t TryEmitGuestProtectSeq(std::uint64_t guest_vaddr, std::uint64_t size_bytes,
                                         std::uint32_t perms);
    std::uint64_t ProtectAckSeq() const noexcept;
    bool EmitGuestPadInput(const PadInput& input);
    // Never waits: motion is resent with the next sample.
    bool TryEmitGuestPadMotion(const PadMotion& motion);
    // Latest controller output requested by the guest (zero before it connects).
    PadFeedback ReadPadFeedback() const noexcept;
    bool EmitGuestEqueueAdd(std::int64_t eq, std::uint64_t ident, std::int16_t filter,
                            std::uint16_t flags, std::uint32_t fflags, std::int64_t data,
                            std::uint64_t udata, int mode, int triggered);
    bool EmitGuestEqueueTrigger(std::int64_t eq, std::uint64_t ident, std::int16_t filter,
                                std::uint64_t trigger_data);
    bool EmitGuestEqueueRemove(std::int64_t eq, std::uint64_t ident, std::int16_t filter);
    bool EmitGuestWriteBack(std::uint64_t guest_vaddr, const void* data, std::uint64_t size_bytes);
    struct GuestLabelWrite {
        std::uint64_t address;
        std::uint32_t value;
    };
    bool TryEmitGraphicsFlip(std::uint64_t lock_address,
                             std::optional<GuestLabelWrite> completion_label, bool interrupt);
    bool TryEmitGraphicsInterrupt(GraphicsInterrupt irq);
    bool TryEmitFlipCompleted(const VideoOutFlipPayload& flip);
    bool TryEmitVideoOutVblank();
    // Runs on the renderer thread so published flips and status queries use the same order.
    bool TryEmitQueuedFlipResult(const VideoOutFlipPayload& flip, Status status);
    // Renderer-thread hint only. The bridge remains the sole ring consumer.
    bool ComputeDoorbellPending() const noexcept;

    TelemetrySnapshot Snapshot() const noexcept { return stats_; }
#ifdef ARMGT_HAS_LEGACY_VULKAN
    const VulkanContext& Vulkan() const noexcept { return vk_; }
#endif
    GuestMemoryMap& Memory() noexcept { return memory_; }

private:
    bool TryPushReversePackets(std::span<ReversePacket> packets);
    bool PushReversePacket(ReversePacket& pkt);
    Status ProcessPacket(const CommandPacket& pkt, RpcMailbox* rpc_reply);
    Status HandleRegionBatch(const RegionBatchPayload& batch, bool mapping);
    Status HandleSubmit(const SubmitPayload& submit, bool is_flip);

    DaemonConfig config_{};
    IRendererTarget* target_ = nullptr;
    int shm_fd_ = -1;
    SharedSessionLayout* session_ = nullptr;
    GuestMemoryMap memory_{};
#ifdef ARMGT_HAS_LEGACY_VULKAN
    VulkanContext vk_{};
#endif

    std::mutex rev_mutex_;
    std::uint64_t next_rev_seq_ = 1;

    bool idle_notification_pending_ = false;
    std::uint32_t pending_submit_done_completions_ = 0;
    TelemetrySnapshot stats_{};
    std::uint64_t flip_count_ = 0;
    std::int64_t last_flip_arg_ = 0;
    std::int32_t current_buffer_ = -1;
    std::uint64_t completed_tick_ = 0;
};

} // namespace armgt
