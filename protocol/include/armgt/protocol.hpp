#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace armgt {

// Shared-memory ABI version and magic.
// All structs in this header are fixed-size, naturally aligned, little-endian,
// and binary-identical between arm64 macOS (daemon) and x86-64 macOS/Windows (guest client).
inline constexpr std::uint32_t kProtocolMagic = 0x54474D52u; // "RMGT"
inline constexpr std::uint32_t kProtocolVersion = 6u;

inline constexpr std::uint64_t kPs4PageSize = 0x4000ull; // 16 KiB PS4 / Apple Silicon page
inline constexpr std::uint64_t kPs4PageMask = kPs4PageSize - 1ull;

inline constexpr std::size_t kRingCapacity = 4096; // Power of 2
inline constexpr std::size_t kRingMask = kRingCapacity - 1;
inline constexpr std::size_t kReverseRingCapacity = 2048; // Power of 2
inline constexpr std::size_t kReverseRingMask = kReverseRingCapacity - 1;
inline constexpr std::size_t kMaxBackingRegions = 16384;
inline constexpr std::uint32_t kVideoOutScratchSlot = kMaxBackingRegions - 1;
inline constexpr std::int64_t kGpuIrqForwardEqueue = -1;
inline constexpr std::uint32_t kReverseVideoOutLabelLock = 1u;
inline constexpr std::size_t kMaxPathBytes = 256;
inline constexpr std::size_t kMaxInlineCmdBuffers = 8;

enum class Opcode : std::uint32_t {
    Noop = 0,
    AttachSession = 1,
    DetachSession = 2,

    // Guest memory lifecycle (shared backing files for zero-copy Apple Silicon UMA)
    MapBackingRegion = 10,
    UnmapBackingRegion = 11,
    ProtectGuestRegion = 12,
    InvalidateMemory = 13,
    MapBackingRegions = 14,
    UnmapBackingRegions = 15,

    // GNM graphics & compute submission (zero-copy PM4 pointers in guest VAddr space)
    SubmitCommandBuffers = 20,
    SubmitAndFlipCommandBuffers = 21,
    SubmitDone = 22,
    MapComputeQueue = 23,
    UnmapComputeQueue = 24,
    DingDong = 25,
    QuerySubmissionIdle = 26,

    // VideoOut presentation
    VideoOutOpen = 30,
    VideoOutRegisterBuffers = 31,
    VideoOutSubmitFlip = 32,
    VideoOutGetFlipStatus = 33,

    // Synchronous page-fault coherency RPC (guest thread -> arm64 renderer)
    GuestFaultRead = 40,
    GuestFaultWrite = 41,

    // Telemetry / control
    QueryStats = 50,
    ShutdownDaemon = 51,
};

// Reverse daemon -> guest notifications (page tracking, equeue interrupts, non-UMA writebacks).
enum class ReverseOpcode : std::uint32_t {
    None = 0,
    GuestProtect = 1,
    GuestEqueueAdd = 2,
    GuestEqueueTrigger = 3,
    GuestEqueueRemove = 4,
    GuestWriteBack = 5,
    GuestPadInput = 6,
    VideoOutFlipCompleted = 7,
    VideoOutFlipRejected = 8,
};

enum class GraphicsInterrupt : std::uint64_t {
    Flip = 0x08,
    SubmissionIdle = 0x09,
    EndOfPipe = 0x40,
};

struct PadInput {
    std::uint32_t buttons;
    std::array<std::uint8_t, 4> sticks;
    std::uint8_t l2;
    std::uint8_t r2;
    std::uint8_t reserved[2];

    bool operator==(const PadInput&) const = default;
};
static_assert(sizeof(PadInput) == 12);

enum class Status : std::int32_t {
    Ok = 0,
    InvalidArg = -1,
    NotMapped = -2,
    TableFull = -3,
    IoError = -4,
    VulkanError = -5,
    Unsupported = -6,
    Timeout = -7,
    Disconnected = -8,
};

struct alignas(8) CmdBufDesc {
    std::uint64_t dcb_gpu_addr = 0;
    std::uint32_t dcb_size_bytes = 0;
    std::uint32_t ccb_size_bytes = 0;
    std::uint64_t ccb_gpu_addr = 0;
};
static_assert(sizeof(CmdBufDesc) == 24);

// Daemon-side scheduling decision after reading a graphics submission.
enum class GraphicsSubmissionMode : std::uint8_t { Synchronous, TimeSliced, DeferRoot };

struct alignas(8) SubmitPayload {
    std::uint32_t count = 0;
    std::uint32_t video_out_handle = 0;
    std::int32_t buffer_index = -1;
    std::uint32_t flip_mode = 0;
    std::int64_t flip_arg = 0;
    std::uint64_t submit_id = 0;
    CmdBufDesc buffers[kMaxInlineCmdBuffers]{};
};
static_assert(sizeof(SubmitPayload) == 224);

struct alignas(8) ComputeQueuePayload {
    std::uint32_t vqueue_id = 0; // One-based GNM virtual ID for doorbells and unmap.
    std::uint32_t pipe_id = 0;
    std::uint32_t queue_id = 0;  // Zero-based allocated virtual slot for map.
    std::uint32_t ring_size_dw = 0;
    std::uint64_t ring_base_addr = 0;
    std::uint64_t read_ptr_addr = 0;
    std::uint32_t next_offs_dw = 0;
    std::uint32_t reserved = 0;
};
static_assert(sizeof(ComputeQueuePayload) == 40);

struct alignas(8) VideoOutRegisterPayload {
    std::uint32_t handle = 0;
    std::uint32_t start_index = 0;
    std::uint32_t buffer_num = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t pitch = 0;
    std::uint32_t pixel_format = 0;
    std::uint32_t tiling_mode = 0;
    std::uint64_t addresses[16]{};
};
static_assert(sizeof(VideoOutRegisterPayload) == 160);

struct alignas(8) VideoOutFlipPayload {
    std::uint32_t handle = 0;
    std::int32_t buffer_index = -1;
    std::int64_t flip_arg = 0;
    std::uint32_t is_eop = 0;
    std::uint32_t reserved = 0;
};
static_assert(sizeof(VideoOutFlipPayload) == 24);

struct alignas(8) FaultPayload {
    std::uint64_t guest_vaddr = 0;
    std::uint64_t size_bytes = 0;
    std::uint32_t is_write = 0;
    std::uint32_t reserved = 0;
};
static_assert(sizeof(FaultPayload) == 24);

struct alignas(8) RegionOpPayload {
    std::uint32_t region_slot = 0;
    std::uint32_t prot_flags = 0;
    std::uint64_t guest_vaddr = 0;
    std::uint64_t size_bytes = 0;
    std::uint64_t file_offset = 0;
};
static_assert(sizeof(RegionOpPayload) == 32);

// Optional v6 RPCs. The mailbox owns these slots until the reply. Each descriptor
// keeps its own physical offset even when adjacent guest ranges share a fence.
inline constexpr std::size_t kMaxRegionBatch = 110;
static_assert(kMaxBackingRegions <= 65536);
struct RegionBatchPayload {
    std::uint32_t count = 0;
    std::array<std::uint16_t, kMaxRegionBatch> slots{};
};
static_assert(sizeof(RegionBatchPayload) == 224);

struct alignas(8) TelemetrySnapshot {
    std::uint64_t commands_processed = 0;
    std::uint64_t submit_calls = 0;
    std::uint64_t flip_calls = 0;
    std::uint64_t dingdong_calls = 0;
    std::uint64_t fault_rpcs = 0;
    std::uint64_t fault_gpu_downloads = 0;
    std::uint64_t fault_clean_hits = 0;
    std::uint64_t pm4_packets_parsed = 0;
    std::uint64_t pm4_draws = 0;
    std::uint64_t pm4_dispatches = 0;
    std::uint64_t pm4_eops = 0;
    std::uint64_t vk_submits = 0;
    std::uint64_t total_handle_ns = 0;
    std::uint64_t active_backing_regions = 0;
};
static_assert(sizeof(TelemetrySnapshot) == 112);

// Fixed 256-byte command slot inside the lock-free guest -> daemon ring buffer.
struct alignas(64) CommandPacket {
    Opcode opcode = Opcode::Noop;
    std::uint32_t flags = 0;
    std::uint64_t seq = 0;
    std::uint64_t timestamp_ns = 0;
    union {
        SubmitPayload submit;
        ComputeQueuePayload compute;
        VideoOutRegisterPayload video_reg;
        VideoOutFlipPayload video_flip;
        FaultPayload fault;
        RegionOpPayload region;
        RegionBatchPayload regions;
        std::array<std::uint8_t, 224> raw;
    } payload{};
    std::uint64_t reserved = 0;
};
static_assert(sizeof(CommandPacket) == 256);

// Fixed 128-byte packet inside the lock-free daemon -> guest reverse ring buffer.
struct alignas(64) ReversePacket {
    ReverseOpcode opcode = ReverseOpcode::None;
    std::uint32_t flags = 0;
    std::uint64_t seq = 0;
    union {
        struct {
            std::uint64_t guest_vaddr;
            std::uint64_t size_bytes;
            std::uint32_t perms; // Core::MemoryPermission bitmask (1=R, 2=W, 4=X)
            std::uint32_t reserved;
        } protect;
        struct {
            std::int64_t eq_handle;
            std::uint64_t ident;
            std::int64_t data;
            std::uint64_t udata;
            std::int16_t filter;
            std::uint16_t ev_flags;
            std::uint32_t fflags;
            std::int32_t mode;
            std::int32_t triggered;
        } equeue;
        struct {
            std::uint64_t guest_vaddr;
            std::uint32_t size_bytes; // <= 64 bytes inline
            std::uint32_t reserved;
            std::uint8_t bytes[64];
        } writeback;
        PadInput pad;
        VideoOutFlipPayload video_flip;
        std::array<std::uint8_t, 96> raw;
    } payload{};
    std::uint64_t reserved0 = 0;
    std::uint64_t reserved1 = 0;
};
static_assert(sizeof(ReversePacket) == 128);

// Synchronous RPC mailbox (used for guest page-fault readbacks, MapBackingRegion,
// SubmitDone, VideoOutOpen/Register/GetFlipStatus, QueryStats).
enum class RpcState : std::uint32_t {
    Idle = 0,
    RequestReady = 1,
    ResponseReady = 2,
};

struct alignas(64) RpcMailbox {
    std::atomic<std::uint32_t> state{static_cast<std::uint32_t>(RpcState::Idle)};
    std::int32_t status = 0;
    std::uint64_t request_seq = 0;
    std::uint64_t daemon_elapsed_ns = 0;
    CommandPacket request{};
    union {
        TelemetrySnapshot stats;
        std::uint32_t submission_idle;
        struct {
            std::int32_t handle;
            std::int32_t result_code;
        } video_out;
        struct {
            std::uint64_t flip_count;
            std::int64_t flip_arg;
            std::uint64_t tsc;
            std::int32_t current_buffer;
            std::int32_t flips_in_queue;
        } flip_status;
        struct {
            std::uint32_t was_gpu_written;
            std::uint32_t downloaded_bytes;
            std::uint64_t completed_tick;
        } fault_result;
        std::array<std::uint8_t, 128> raw;
    } response{};
};
static_assert(sizeof(RpcMailbox) % 64 == 0);

// Shared guest backing-file descriptor slot.
struct alignas(64) BackingRegionDesc {
    std::atomic<std::uint32_t> active{0};
    std::uint32_t generation = 0;
    std::uint64_t guest_vaddr = 0;
    std::uint64_t size_bytes = 0;
    std::uint64_t file_offset = 0;
    std::uint32_t prot_flags = 0;
    std::uint32_t reserved = 0;
    char posix_path[kMaxPathBytes]{};
};
static_assert(sizeof(BackingRegionDesc) == 320);

// Top-level shared-memory layout mapped by both armgt-daemon and armgt-client.
struct alignas(64) SharedSessionLayout {
    // Header (cache line 0)
    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    std::uint32_t ring_capacity = 0;
    std::uint32_t max_regions = 0;
    std::atomic<std::uint32_t> daemon_ready{0};
    std::atomic<std::uint32_t> client_connected{0};
    std::atomic<std::uint32_t> shutdown_requested{0};
    std::uint32_t daemon_pid = 0;
    std::uint32_t client_pid = 0;
    std::uint32_t rev_ring_capacity = 0;
    std::atomic<std::uint32_t> daemon_wake_seq{0};
    std::atomic<std::uint32_t> daemon_sleeping{0};
    std::atomic<std::uint32_t> rev_waiter_sleeping{0};
    std::atomic<std::uint32_t> rpc_waiter_sleeping{0};
    std::atomic<std::uint32_t> submit_done_waiter_sleeping{0};
    std::atomic<std::uint32_t> completed_submit_dones{0};

    // Forward ring indices (guest -> daemon) on separate cache lines
    alignas(64) std::atomic<std::uint64_t> ring_write_idx{0};
    alignas(64) std::atomic<std::uint64_t> ring_read_idx{0};

    // Reverse ring indices (daemon -> guest) + protect ack sequence
    alignas(64) std::atomic<std::uint64_t> rev_ring_write_idx{0};
    alignas(64) std::atomic<std::uint64_t> rev_ring_read_idx{0};
    alignas(64) std::atomic<std::uint64_t> protect_ack_seq{0};

    // Dedicated synchronous RPC mailbox (guest threads serialize via client mutex)
    alignas(64) RpcMailbox rpc{};

    // Shared backing-file table
    alignas(64) BackingRegionDesc regions[kMaxBackingRegions]{};

    // Lock-free SPSC async command ring (guest -> daemon)
    alignas(64) CommandPacket ring[kRingCapacity]{};

    // Lock-free SPSC reverse notification ring (daemon -> guest)
    alignas(64) ReversePacket rev_ring[kReverseRingCapacity]{};
};

} // namespace armgt
