#pragma once

#include "armgt/protocol.hpp"

#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <string_view>

namespace armgt {

struct FaultRpcResult {
    Status status = Status::Ok;
    bool was_gpu_written = false;
    std::uint32_t downloaded_bytes = 0;
    std::uint64_t completed_tick = 0;
    std::uint64_t daemon_elapsed_ns = 0;
};

struct FlipStatusResult {
    Status status = Status::Ok;
    std::uint64_t flip_count = 0;
    std::int64_t flip_arg = 0;
    std::uint64_t tsc = 0;
    std::int32_t current_buffer = -1;
    std::int32_t flips_in_queue = 0;
};

// Cross-platform guest proxy client (compiles on macOS x86-64/arm64 AND Win64 x86-64).
// Connects to a native arm64 armgt-daemon via a shared backing file (e.g. /tmp/armgt.shm
// on macOS, or Z:\tmp\armgt.shm from inside NotProton/Wine).
class Client {
public:
    Client() = default;
    ~Client();

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    Status Connect(const std::string& shm_path, std::uint32_t timeout_ms = 5000);
    void Disconnect();
    bool IsConnected() const noexcept { return session_ != nullptr; }

    // Registers a file-backed guest memory span so armgt-daemon can mmap it zero-copy.
    Status MapBackingRegion(std::uint32_t slot,
                            std::uint64_t guest_vaddr,
                            std::uint64_t size_bytes,
                            std::uint64_t file_offset,
                            std::uint32_t prot_flags,
                            const std::string& posix_path);
    Status UnmapBackingRegion(std::uint32_t slot);
    // Install unused slots in order. A mapping error leaves the successful prefix mapped.
    Status MapBackingRegions(std::span<const RegionOpPayload> regions, const std::string& path);
    // As with guest range carving, missing slots are already unmapped.
    Status UnmapBackingRegions(std::span<const std::uint32_t> slots);
    Status ProtectGuestRegion(std::uint64_t guest_vaddr, std::uint64_t size_bytes, std::uint32_t prot_flags);
    Status InvalidateMemory(std::uint64_t guest_vaddr, std::uint64_t size_bytes);

    // Async GNM submission (pushes to lock-free SPSC ring).
    Status SubmitCommandBuffers(const CmdBufDesc* buffers, std::uint32_t count);
    Status SubmitAndFlipCommandBuffers(const CmdBufDesc* buffers,
                                       std::uint32_t count,
                                       std::uint32_t video_out_handle,
                                       std::int32_t buffer_index,
                                       std::uint32_t flip_mode,
                                       std::int64_t flip_arg);
    Status MapComputeQueue(std::uint32_t pipe_id,
                           std::uint32_t queue_id,
                           std::uint64_t ring_base_addr,
                           std::uint64_t read_ptr_addr,
                           std::uint32_t ring_size_dw);
    Status UnmapComputeQueue(std::uint32_t vqueue_id);
    Status DingDong(std::uint32_t vqueue_id, std::uint32_t next_offs_dw);
    Status SubmitAsc(std::uint32_t vqueue_id, std::uint64_t acb_gpu_addr, std::uint32_t acb_size_dw);

    // VideoOut RPCs.
    Status VideoOutOpen(std::int32_t& out_handle);
    Status VideoOutRegisterBuffers(std::uint32_t handle,
                                   std::uint32_t start_index,
                                   const std::uint64_t* addresses,
                                   std::uint32_t buffer_num,
                                   std::uint32_t width,
                                   std::uint32_t height,
                                   std::uint32_t pitch,
                                   std::uint32_t pixel_format,
                                   std::uint32_t tiling_mode,
                                   std::int32_t& out_result_code);
    Status VideoOutSubmitFlip(std::uint32_t handle,
                              std::int32_t buffer_index,
                              std::int64_t flip_arg,
                              bool is_eop,
                              std::uint32_t game_tick = 0,
                              bool taking_photo = false);

    // Synchronous RPCs.
    Status QuerySubmissionIdle(bool& idle);
    Status SubmitDone(bool notify_idle = false);
    // Pipelined async SubmitDone: pushes SubmitDone onto the command ring and only waits if more
    // than max_in_flight earlier frames are still pending in armgt-daemon.
    Status SubmitDonePipelined(std::uint32_t max_in_flight = 1);
    FlipStatusResult GetFlipStatus();
    FaultRpcResult GuestFaultRead(std::uint64_t guest_vaddr, std::uint64_t size_bytes);
    FaultRpcResult GuestFaultWrite(std::uint64_t guest_vaddr, std::uint64_t size_bytes);
    Status QueryStats(TelemetrySnapshot& out_stats);
    Status ShutdownDaemon();

    // Reverse ring consumer (daemon -> guest page protects, equeue events, writebacks).
    bool PollReversePacket(ReversePacket& out_pkt);
    void WaitReversePacket(std::uint32_t timeout_us);
    void AckProtectSeq(std::uint64_t seq);

    // Controller output (scePad). Lock-free; armgt-daemon applies the latest values.
    void SetPadVibration(std::uint8_t large_motor, std::uint8_t small_motor) noexcept;
    void SetPadLightBar(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept;
    void ResetPadLightBar() noexcept;
    void ResetPadOrientation() noexcept;

private:
    Status PushRingBlocking(const CommandPacket& pkt, std::uint32_t timeout_ms = 5000);
    Status CallRpc(const CommandPacket& req, RpcMailbox& out_reply,
                   std::uint32_t timeout_ms = 5000, std::string_view backing_path = {},
                   std::span<const RegionOpPayload> maps = {});

    // RPCs own the single mailbox until the reply is consumed. Packet
    // publication uses tx_mutex_ for both paths, always after rpc_mutex_
    // when both are needed.
    std::mutex rpc_mutex_;
    std::mutex tx_mutex_;
    SharedSessionLayout* session_ = nullptr;
    std::uint64_t next_seq_ = 1;
    std::uint32_t submit_done_sent_ = 0;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int shm_fd_ = -1;
#endif
};

} // namespace armgt

// C ABI bridge for linking directly into RyGT7's Win64 libSceVideoOut.prx proxy.
extern "C" {
void* armgt_client_create();
void armgt_client_destroy(void* handle);
int32_t armgt_client_connect(void* handle, const char* shm_path, uint32_t timeout_ms);
void armgt_client_disconnect(void* handle);
int32_t armgt_client_map_backing(void* handle,
                                 uint32_t slot,
                                 uint64_t guest_vaddr,
                                 uint64_t size_bytes,
                                 uint64_t file_offset,
                                 uint32_t prot_flags,
                                 const char* posix_path);
int32_t armgt_client_unmap_backing(void* handle, uint32_t slot);
int32_t armgt_client_invalidate_memory(void* handle, uint64_t guest_vaddr, uint64_t size_bytes);
int32_t armgt_client_submit_dcb(void* handle, uint64_t dcb_gpu_addr, uint32_t dcb_size_bytes);
int32_t armgt_client_submit_buffers(void* handle, const armgt::CmdBufDesc* buffers, uint32_t count);
int32_t armgt_client_submit_and_flip(void* handle,
                                     const armgt::CmdBufDesc* buffers,
                                     uint32_t count,
                                     uint32_t video_out_handle,
                                     int32_t buffer_index,
                                     uint32_t flip_mode,
                                     int64_t flip_arg);
int32_t armgt_client_submit_done(void* handle);
int32_t armgt_client_map_compute_queue(void* handle,
                                       uint32_t pipe_id,
                                       uint32_t queue_id,
                                       uint64_t ring_base_addr,
                                       uint64_t read_ptr_addr,
                                       uint32_t ring_size_dw);
int32_t armgt_client_unmap_compute_queue(void* handle, uint32_t vqueue_id);
int32_t armgt_client_ding_dong(void* handle, uint32_t vqueue_id, uint32_t next_offs_dw);
int32_t armgt_client_video_out_open(void* handle, int32_t* out_vo_handle);
int32_t armgt_client_video_out_register_buffers(void* handle,
                                                uint32_t vo_handle,
                                                uint32_t start_index,
                                                const uint64_t* addresses,
                                                uint32_t buffer_num,
                                                uint32_t width,
                                                uint32_t height,
                                                uint32_t pitch,
                                                uint32_t pixel_format,
                                                uint32_t tiling_mode,
                                                int32_t* out_result_code);
int32_t armgt_client_video_out_submit_flip(void* handle,
                                           uint32_t vo_handle,
                                           int32_t buffer_index,
                                           int64_t flip_arg,
                                           uint32_t is_eop);
int32_t armgt_client_guest_fault_read(void* handle,
                                      uint64_t guest_vaddr,
                                      uint64_t size_bytes,
                                      uint32_t* out_was_gpu_written);
int32_t armgt_client_guest_fault_write(void* handle,
                                       uint64_t guest_vaddr,
                                       uint64_t size_bytes,
                                       uint32_t* out_was_gpu_written);
int32_t armgt_client_poll_reverse(void* handle, armgt::ReversePacket* out_pkt);
void armgt_client_ack_protect(void* handle, uint64_t seq);
}
