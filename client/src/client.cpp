#include "armgt/client.hpp"
#include "armgt/shm_ring.hpp"

#include <algorithm>
#include <bitset>
#include <cstdio>
#include <cstring>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace armgt {
namespace {
// Mapping and readback can wait behind a frame that is compiling pipelines.
constexpr std::uint32_t kMemoryRpcTimeoutMs = 120'000;
}

Client::~Client() {
    Disconnect();
}

Status Client::Connect(const std::string& shm_path, std::uint32_t timeout_ms) {
    Disconnect();
    if (shm_path.empty()) {
        return Status::InvalidArg;
    }

    const std::uint64_t deadline = MonotonicNowNs() + static_cast<std::uint64_t>(timeout_ms) * 1'000'000ull;

#ifdef _WIN32
    HANDLE fh = INVALID_HANDLE_VALUE;
    while (true) {
        fh = CreateFileA(shm_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh != INVALID_HANDLE_VALUE) {
            LARGE_INTEGER sz{};
            if (GetFileSizeEx(fh, &sz) &&
                static_cast<std::size_t>(sz.QuadPart) >= sizeof(SharedSessionLayout)) {
                break;
            }
            CloseHandle(fh);
            fh = INVALID_HANDLE_VALUE;
        }
        if (MonotonicNowNs() >= deadline) return Status::Timeout;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READWRITE, 0,
                                   static_cast<DWORD>(sizeof(SharedSessionLayout)), nullptr);
    if (!mh) {
        CloseHandle(fh);
        return Status::IoError;
    }
    void* view = MapViewOfFile(mh, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(SharedSessionLayout));
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        return Status::IoError;
    }
    file_handle_ = fh;
    mapping_handle_ = mh;
    session_ = static_cast<SharedSessionLayout*>(view);
#else
    int fd = -1;
    while (true) {
        fd = ::open(shm_path.c_str(), O_RDWR);
        if (fd >= 0) {
            struct stat st{};
            if (::fstat(fd, &st) == 0 &&
                static_cast<std::size_t>(st.st_size) >= sizeof(SharedSessionLayout)) {
                break;
            }
            ::close(fd);
            fd = -1;
        }
        if (MonotonicNowNs() >= deadline) return Status::Timeout;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    void* view = ::mmap(nullptr, sizeof(SharedSessionLayout), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        return Status::IoError;
    }
    shm_fd_ = fd;
    session_ = static_cast<SharedSessionLayout*>(view);
#endif

    while (session_->daemon_ready.load(std::memory_order_acquire) == 0) {
        if (MonotonicNowNs() >= deadline) {
            Disconnect();
            return Status::Timeout;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if (!ValidateSharedSession(session_)) {
        Disconnect();
        return Status::InvalidArg;
    }
    submit_done_sent_ = session_->completed_submit_dones.load(std::memory_order_acquire);

#ifdef _WIN32
    session_->client_pid = static_cast<std::uint32_t>(GetCurrentProcessId());
#else
    session_->client_pid = static_cast<std::uint32_t>(::getpid());
#endif

    CommandPacket attach{};
    attach.opcode = Opcode::AttachSession;
    RpcMailbox reply{};
    return CallRpc(attach, reply, timeout_ms);
}

void Client::Disconnect() {
    if (session_) {
        if (session_->daemon_ready.load(std::memory_order_acquire) != 0) {
            CommandPacket detach{};
            detach.opcode = Opcode::DetachSession;
            RpcMailbox reply{};
            CallRpc(detach, reply, 250);
        }
#ifdef _WIN32
        UnmapViewOfFile(session_);
        if (mapping_handle_) CloseHandle(static_cast<HANDLE>(mapping_handle_));
        if (file_handle_) CloseHandle(static_cast<HANDLE>(file_handle_));
        mapping_handle_ = nullptr;
        file_handle_ = nullptr;
#else
        ::munmap(session_, sizeof(SharedSessionLayout));
        if (shm_fd_ >= 0) ::close(shm_fd_);
        shm_fd_ = -1;
#endif
        session_ = nullptr;
    }
}

Status Client::PushRingBlocking(const CommandPacket& pkt, std::uint32_t timeout_ms) {
    if (!session_) return Status::Disconnected;
    const std::uint64_t deadline = MonotonicNowNs() + static_cast<std::uint64_t>(timeout_ms) * 1'000'000ull;
    std::uint32_t spins = 0;
    while (!RingTryPush(session_, pkt)) {
        if (session_->daemon_ready.load(std::memory_order_acquire) == 0) {
            return Status::Disconnected;
        }
        if (MonotonicNowNs() >= deadline) {
            return Status::Timeout;
        }
        if (++spins < 4096) {
            CpuRelax();
#ifdef _WIN32
        } else if (spins < 8192) {
            SwitchToThread();
#endif
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(25));
        }
    }
    return Status::Ok;
}

Status Client::CallRpc(const CommandPacket& req, RpcMailbox& out_reply, std::uint32_t timeout_ms,
                       std::string_view backing_path, std::span<const RegionOpPayload> maps) {
    std::scoped_lock mailbox_lock(rpc_mutex_);
    std::unique_lock publish_lock(tx_mutex_);
    if (!session_) return Status::Disconnected;

    const std::uint64_t deadline = MonotonicNowNs() + static_cast<std::uint64_t>(timeout_ms) * 1'000'000ull;
    auto& rpc = session_->rpc;
    for (std::uint32_t spins = 0;; ++spins) {
        if (session_->daemon_ready.load(std::memory_order_acquire) == 0) {
            return Status::Disconnected;
        }
        const auto state = static_cast<RpcState>(rpc.state.load(std::memory_order_acquire));
        if (state == RpcState::Idle) break;
        if (state == RpcState::ResponseReady) {
            // Only a previous caller that timed out can leave a reply under this writer lock.
            rpc.state.store(static_cast<std::uint32_t>(RpcState::Idle), std::memory_order_release);
            break;
        }
        if (MonotonicNowNs() >= deadline) {
            std::fprintf(stderr, "[armgt-client] RPC %u timed out waiting for reply to sequence %llu\n",
                         static_cast<unsigned>(req.opcode),
                         static_cast<unsigned long long>(rpc.request_seq));
            return Status::Timeout;
        }
        if (spins < 4096) {
            CpuRelax();
#ifdef _WIN32
        } else if (spins < 8192) {
            SwitchToThread();
#endif
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(25));
        }
    }

    // A previous RPC may have timed out with the daemon still reading the descriptors.
    // Publish only after acquiring the idle mailbox, under the same lock as its request.
    if (req.opcode == Opcode::MapBackingRegions) {
        for (const auto& region : maps) {
            if (session_->regions[region.region_slot].active.load(std::memory_order_acquire)) {
                return Status::InvalidArg;
            }
        }
    }
    for (const auto& region : maps) {
        auto& desc = session_->regions[region.region_slot];
        desc.guest_vaddr = region.guest_vaddr;
        desc.size_bytes = region.size_bytes;
        desc.file_offset = region.file_offset;
        desc.prot_flags = region.prot_flags;
        std::memset(desc.posix_path, 0, sizeof(desc.posix_path));
        std::memcpy(desc.posix_path, backing_path.data(), backing_path.size());
        ++desc.generation;
    }

    CommandPacket copy = req;
    copy.seq = next_seq_++;
    copy.timestamp_ns = MonotonicNowNs();
    session_->rpc.request_seq = copy.seq;
    session_->rpc.request = copy;
    session_->rpc.state.store(static_cast<std::uint32_t>(RpcState::RequestReady),
                              std::memory_order_release);
    WakeDaemonIfSleeping(session_);
    // GPU readback can take a whole frame. Let other guest threads publish
    // work behind the fault while this thread waits. The bridge merges the
    // ring and mailbox by sequence number. Mapping changes still exclude
    // all other submissions until the daemon has acknowledged them.
    if (req.opcode == Opcode::GuestFaultRead || req.opcode == Opcode::GuestFaultWrite) {
        publish_lock.unlock();
    }

    std::uint32_t spins = 0;
    while (session_->rpc.state.load(std::memory_order_acquire) !=
           static_cast<std::uint32_t>(RpcState::ResponseReady)) {
        if (session_->daemon_ready.load(std::memory_order_acquire) == 0) {
            return Status::Disconnected;
        }
        if (MonotonicNowNs() >= deadline) {
            std::fprintf(stderr, "[armgt-client] RPC %u timed out after publishing sequence %llu\n",
                         static_cast<unsigned>(req.opcode), static_cast<unsigned long long>(copy.seq));
            return Status::Timeout;
        }
        if (++spins < 1024) {
            CpuRelax();
#ifdef _WIN32
        } else if (spins < 8192) {
            SwitchToThread();
#endif
        } else {
            WaitRpcResponse(session_, static_cast<std::uint32_t>(RpcState::RequestReady), 200'000ull);
        }
    }

    out_reply.status = session_->rpc.status;
    out_reply.request_seq = session_->rpc.request_seq;
    out_reply.daemon_elapsed_ns = session_->rpc.daemon_elapsed_ns;
    out_reply.response = session_->rpc.response;

    session_->rpc.state.store(static_cast<std::uint32_t>(RpcState::Idle), std::memory_order_release);
    return static_cast<Status>(out_reply.status);
}

Status Client::MapBackingRegion(std::uint32_t slot,
                                std::uint64_t guest_vaddr,
                                std::uint64_t size_bytes,
                                std::uint64_t file_offset,
                                std::uint32_t prot_flags,
                                const std::string& posix_path) {
    if (!session_) return Status::Disconnected;
    if (slot >= kMaxBackingRegions || posix_path.empty() || posix_path.size() >= kMaxPathBytes) {
        return Status::InvalidArg;
    }

    CommandPacket req{};
    req.opcode = Opcode::MapBackingRegion;
    req.payload.region.region_slot = slot;
    req.payload.region.guest_vaddr = guest_vaddr;
    req.payload.region.size_bytes = size_bytes;
    req.payload.region.file_offset = file_offset;
    req.payload.region.prot_flags = prot_flags;
    RpcMailbox reply{};
    return CallRpc(req, reply, kMemoryRpcTimeoutMs, posix_path, {&req.payload.region, 1});
}

Status Client::UnmapBackingRegion(std::uint32_t slot) {
    if (!session_) return Status::Disconnected;
    if (slot >= kMaxBackingRegions) return Status::InvalidArg;
    CommandPacket req{};
    req.opcode = Opcode::UnmapBackingRegion;
    req.payload.region.region_slot = slot;
    RpcMailbox reply{};
    return CallRpc(req, reply, kMemoryRpcTimeoutMs);
}

Status Client::MapBackingRegions(std::span<const RegionOpPayload> regions, const std::string& path) {
    if (!session_) return Status::Disconnected;
    if (path.empty() || path.size() >= kMaxPathBytes) return Status::InvalidArg;
    std::bitset<kMaxBackingRegions> seen;
    for (const auto& r : regions) {
        if (r.region_slot >= kMaxBackingRegions || seen[r.region_slot] || !r.size_bytes ||
            r.guest_vaddr > UINT64_MAX - r.size_bytes || r.file_offset > UINT64_MAX - r.size_bytes) {
            return Status::InvalidArg;
        }
        seen.set(r.region_slot);
    }
    while (!regions.empty()) {
        const auto batch = regions.first(std::min(regions.size(), kMaxRegionBatch));
        CommandPacket req{};
        req.opcode = Opcode::MapBackingRegions;
        req.payload.regions = {};
        for (const auto& r : batch) {
            req.payload.regions.slots[req.payload.regions.count++] = static_cast<std::uint16_t>(r.region_slot);
        }
        RpcMailbox reply{};
        const auto st = CallRpc(req, reply, kMemoryRpcTimeoutMs, path, batch);
        if (st == Status::Unsupported) {
            // Older v6 daemons reject this opcode before processing any slots.
            for (const auto& r : regions) {
                const auto single = MapBackingRegion(r.region_slot, r.guest_vaddr, r.size_bytes,
                                                     r.file_offset, r.prot_flags, path);
                if (single != Status::Ok) return single;
            }
            return Status::Ok;
        }
        if (st != Status::Ok) return st;
        regions = regions.subspan(batch.size());
    }
    return Status::Ok;
}

Status Client::UnmapBackingRegions(std::span<const std::uint32_t> slots) {
    if (!session_) return Status::Disconnected;
    if (std::ranges::any_of(slots, [](auto s) { return s >= kMaxBackingRegions; })) {
        return Status::InvalidArg;
    }
    while (!slots.empty()) {
        const auto batch = slots.first(std::min(slots.size(), kMaxRegionBatch));
        CommandPacket req{};
        req.opcode = Opcode::UnmapBackingRegions;
        req.payload.regions = {};
        for (const auto slot : batch) {
            req.payload.regions.slots[req.payload.regions.count++] = static_cast<std::uint16_t>(slot);
        }
        RpcMailbox reply{};
        const auto st = CallRpc(req, reply, kMemoryRpcTimeoutMs);
        if (st == Status::Unsupported) {
            for (const auto slot : slots) {
                const auto single = UnmapBackingRegion(slot);
                if (single != Status::Ok && single != Status::NotMapped) return single;
            }
            return Status::Ok;
        }
        if (st != Status::Ok) return st;
        slots = slots.subspan(batch.size());
    }
    return Status::Ok;
}

Status Client::ProtectGuestRegion(std::uint64_t guest_vaddr,
                                  std::uint64_t size_bytes,
                                  std::uint32_t prot_flags) {
    CommandPacket req{};
    req.opcode = Opcode::ProtectGuestRegion;
    req.payload.region.guest_vaddr = guest_vaddr;
    req.payload.region.size_bytes = size_bytes;
    req.payload.region.prot_flags = prot_flags;
    RpcMailbox reply{};
    return CallRpc(req, reply, kMemoryRpcTimeoutMs);
}

Status Client::InvalidateMemory(std::uint64_t guest_vaddr, std::uint64_t size_bytes) {
    CommandPacket req{};
    req.opcode = Opcode::InvalidateMemory;
    req.payload.fault.guest_vaddr = guest_vaddr;
    req.payload.fault.size_bytes = size_bytes;
    req.payload.fault.is_write = 1;
    RpcMailbox reply{};
    return CallRpc(req, reply, kMemoryRpcTimeoutMs);
}

Status Client::SubmitCommandBuffers(const CmdBufDesc* buffers, std::uint32_t count) {
    if (!buffers || count == 0 || count > kMaxInlineCmdBuffers) {
        return Status::InvalidArg;
    }
    std::scoped_lock lock(tx_mutex_);
    CommandPacket pkt{};
    pkt.opcode = Opcode::SubmitCommandBuffers;
    pkt.seq = next_seq_++;
    pkt.timestamp_ns = MonotonicNowNs();
    pkt.payload.submit.count = count;
    pkt.payload.submit.submit_id = pkt.seq;
    for (std::uint32_t i = 0; i < count; ++i) {
        pkt.payload.submit.buffers[i] = buffers[i];
    }
    return PushRingBlocking(pkt);
}

Status Client::SubmitAndFlipCommandBuffers(const CmdBufDesc* buffers,
                                           std::uint32_t count,
                                           std::uint32_t video_out_handle,
                                           std::int32_t buffer_index,
                                           std::uint32_t flip_mode,
                                           std::int64_t flip_arg) {
    if (!buffers || count == 0 || count > kMaxInlineCmdBuffers) {
        return Status::InvalidArg;
    }
    std::scoped_lock lock(tx_mutex_);
    CommandPacket pkt{};
    pkt.opcode = Opcode::SubmitAndFlipCommandBuffers;
    pkt.seq = next_seq_++;
    pkt.timestamp_ns = MonotonicNowNs();
    pkt.payload.submit.count = count;
    pkt.payload.submit.video_out_handle = video_out_handle;
    pkt.payload.submit.buffer_index = buffer_index;
    pkt.payload.submit.flip_mode = flip_mode;
    pkt.payload.submit.flip_arg = flip_arg;
    pkt.payload.submit.submit_id = pkt.seq;
    for (std::uint32_t i = 0; i < count; ++i) {
        pkt.payload.submit.buffers[i] = buffers[i];
    }
    return PushRingBlocking(pkt);
}

Status Client::MapComputeQueue(std::uint32_t pipe_id,
                               std::uint32_t queue_id,
                               std::uint64_t ring_base_addr,
                               std::uint64_t read_ptr_addr,
                               std::uint32_t ring_size_dw) {
    CommandPacket req{};
    req.opcode = Opcode::MapComputeQueue;
    req.payload.compute.pipe_id = pipe_id;
    req.payload.compute.queue_id = queue_id;
    req.payload.compute.ring_base_addr = ring_base_addr;
    req.payload.compute.read_ptr_addr = read_ptr_addr;
    req.payload.compute.ring_size_dw = ring_size_dw;
    RpcMailbox reply{};
    return CallRpc(req, reply);
}

Status Client::UnmapComputeQueue(std::uint32_t vqueue_id) {
    CommandPacket req{};
    req.opcode = Opcode::UnmapComputeQueue;
    req.payload.compute.vqueue_id = vqueue_id;
    RpcMailbox reply{};
    return CallRpc(req, reply);
}

Status Client::DingDong(std::uint32_t vqueue_id, std::uint32_t next_offs_dw) {
    std::scoped_lock lock(tx_mutex_);
    CommandPacket pkt{};
    pkt.opcode = Opcode::DingDong;
    pkt.seq = next_seq_++;
    pkt.timestamp_ns = MonotonicNowNs();
    pkt.payload.compute.vqueue_id = vqueue_id;
    pkt.payload.compute.next_offs_dw = next_offs_dw;
    return PushRingBlocking(pkt);
}

Status Client::SubmitAsc(std::uint32_t vqueue_id, std::uint64_t acb_gpu_addr,
                         std::uint32_t acb_size_dw) {
    std::scoped_lock lock(tx_mutex_);
    CommandPacket pkt{};
    pkt.opcode = Opcode::DingDong;
    pkt.seq = next_seq_++;
    pkt.timestamp_ns = MonotonicNowNs();
    pkt.payload.compute.vqueue_id = vqueue_id;
    pkt.payload.compute.ring_base_addr = acb_gpu_addr;
    pkt.payload.compute.ring_size_dw = acb_size_dw;
    return PushRingBlocking(pkt);
}

Status Client::VideoOutOpen(std::int32_t& out_handle) {
    CommandPacket req{};
    req.opcode = Opcode::VideoOutOpen;
    RpcMailbox reply{};
    const Status st = CallRpc(req, reply);
    out_handle = reply.response.video_out.handle;
    return st;
}

Status Client::VideoOutRegisterBuffers(std::uint32_t handle,
                                       std::uint32_t start_index,
                                       const std::uint64_t* addresses,
                                       std::uint32_t buffer_num,
                                       std::uint32_t width,
                                       std::uint32_t height,
                                       std::uint32_t pitch,
                                       std::uint32_t pixel_format,
                                       std::uint32_t tiling_mode,
                                       std::int32_t& out_result_code) {
    if (!addresses || buffer_num == 0 || buffer_num > 16) {
        return Status::InvalidArg;
    }
    CommandPacket req{};
    req.opcode = Opcode::VideoOutRegisterBuffers;
    req.payload.video_reg.handle = handle;
    req.payload.video_reg.start_index = start_index;
    req.payload.video_reg.buffer_num = buffer_num;
    req.payload.video_reg.width = width;
    req.payload.video_reg.height = height;
    req.payload.video_reg.pitch = pitch;
    req.payload.video_reg.pixel_format = pixel_format;
    req.payload.video_reg.tiling_mode = tiling_mode;
    for (std::uint32_t i = 0; i < buffer_num; ++i) {
        req.payload.video_reg.addresses[i] = addresses[i];
    }
    RpcMailbox reply{};
    const Status st = CallRpc(req, reply);
    out_result_code = reply.response.video_out.result_code;
    return st;
}

Status Client::VideoOutSubmitFlip(std::uint32_t handle,
                                  std::int32_t buffer_index,
                                  std::int64_t flip_arg,
                                  bool is_eop,
                                  std::uint32_t game_tick,
                                  bool taking_photo) {
    std::scoped_lock lock(tx_mutex_);
    CommandPacket pkt{};
    pkt.opcode = Opcode::VideoOutSubmitFlip;
    pkt.flags = taking_photo ? kFlipTakingPhoto : 0u;
    pkt.seq = next_seq_++;
    pkt.timestamp_ns = MonotonicNowNs();
    pkt.payload.video_flip.handle = handle;
    pkt.payload.video_flip.buffer_index = buffer_index;
    pkt.payload.video_flip.flip_arg = flip_arg;
    pkt.payload.video_flip.is_eop = is_eop ? 1u : 0u;
    pkt.payload.video_flip.game_tick = game_tick;
    return PushRingBlocking(pkt);
}

Status Client::QuerySubmissionIdle(bool& idle) {
    CommandPacket req{};
    req.opcode = Opcode::QuerySubmissionIdle;
    RpcMailbox reply{};
    const auto status = CallRpc(req, reply);
    if (status == Status::Ok) idle = reply.response.submission_idle != 0;
    return status;
}

Status Client::SubmitDone(bool notify_idle) {
    CommandPacket req{};
    req.opcode = Opcode::SubmitDone;
    req.flags = notify_idle;
    RpcMailbox reply{};
    return CallRpc(req, reply);
}

Status Client::SubmitDonePipelined(std::uint32_t max_in_flight) {
    std::uint32_t target_sent = 0;
    {
        std::scoped_lock lock(tx_mutex_);
        if (!session_) return Status::Disconnected;
        CommandPacket pkt{};
        pkt.opcode = Opcode::SubmitDone;
        pkt.flags = 2u; // track_completion in completed_submit_dones
        pkt.seq = next_seq_++;
        pkt.timestamp_ns = MonotonicNowNs();
        const Status st = PushRingBlocking(pkt);
        if (st != Status::Ok) return st;
        target_sent = ++submit_done_sent_;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (;;) {
        if (!session_) return Status::Disconnected;
        const std::uint32_t completed =
            session_->completed_submit_dones.load(std::memory_order_acquire);
        const auto in_flight = static_cast<std::int32_t>(target_sent - completed);
        if (in_flight <= static_cast<std::int32_t>(max_in_flight)) {
            return Status::Ok;
        }
        if (session_->shutdown_requested.load(std::memory_order_acquire) != 0) {
            return Status::Disconnected;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return Status::Timeout;
        }
        WaitSubmitDoneProgress(session_, completed, 5'000'000ULL);
    }
}

FlipStatusResult Client::GetFlipStatus() {
    CommandPacket req{};
    req.opcode = Opcode::VideoOutGetFlipStatus;
    RpcMailbox reply{};
    FlipStatusResult res{};
    res.status = CallRpc(req, reply);
    if (res.status == Status::Ok) {
        res.flip_count = reply.response.flip_status.flip_count;
        res.flip_arg = reply.response.flip_status.flip_arg;
        res.tsc = reply.response.flip_status.tsc;
        res.current_buffer = reply.response.flip_status.current_buffer;
        res.flips_in_queue = reply.response.flip_status.flips_in_queue;
    }
    return res;
}

FaultRpcResult Client::GuestFaultRead(std::uint64_t guest_vaddr, std::uint64_t size_bytes) {
    CommandPacket req{};
    req.opcode = Opcode::GuestFaultRead;
    req.payload.fault.guest_vaddr = guest_vaddr;
    req.payload.fault.size_bytes = size_bytes;
    req.payload.fault.is_write = 0;
    RpcMailbox reply{};
    FaultRpcResult res{};
    res.status = CallRpc(req, reply, kMemoryRpcTimeoutMs);
    if (res.status == Status::Ok) {
        res.was_gpu_written = reply.response.fault_result.was_gpu_written != 0;
        res.downloaded_bytes = reply.response.fault_result.downloaded_bytes;
        res.completed_tick = reply.response.fault_result.completed_tick;
        res.daemon_elapsed_ns = reply.daemon_elapsed_ns;
    }
    return res;
}

FaultRpcResult Client::GuestFaultWrite(std::uint64_t guest_vaddr, std::uint64_t size_bytes) {
    CommandPacket req{};
    req.opcode = Opcode::GuestFaultWrite;
    req.payload.fault.guest_vaddr = guest_vaddr;
    req.payload.fault.size_bytes = size_bytes;
    req.payload.fault.is_write = 1;
    RpcMailbox reply{};
    FaultRpcResult res{};
    res.status = CallRpc(req, reply, kMemoryRpcTimeoutMs);
    if (res.status == Status::Ok) {
        res.was_gpu_written = reply.response.fault_result.was_gpu_written != 0;
        res.downloaded_bytes = reply.response.fault_result.downloaded_bytes;
        res.completed_tick = reply.response.fault_result.completed_tick;
        res.daemon_elapsed_ns = reply.daemon_elapsed_ns;
    }
    return res;
}

Status Client::QueryStats(TelemetrySnapshot& out_stats) {
    CommandPacket req{};
    req.opcode = Opcode::QueryStats;
    RpcMailbox reply{};
    const Status st = CallRpc(req, reply);
    if (st == Status::Ok) {
        out_stats = reply.response.stats;
    }
    return st;
}

Status Client::ShutdownDaemon() {
    CommandPacket req{};
    req.opcode = Opcode::ShutdownDaemon;
    RpcMailbox reply{};
    return CallRpc(req, reply, 1000);
}

bool Client::PollReversePacket(ReversePacket& out_pkt) {
    if (!session_) return false;
    return ReverseRingTryPop(session_, out_pkt);
}

void Client::WaitReversePacket(std::uint32_t timeout_us) {
    if (!session_) return;
    WaitReverseWake(session_, static_cast<std::uint64_t>(timeout_us) * 1000ull);
}

void Client::AckProtectSeq(std::uint64_t seq) {
    if (!session_) return;
    session_->protect_ack_seq.store(seq, std::memory_order_release);
}

void Client::SetPadVibration(std::uint8_t large_motor, std::uint8_t small_motor) noexcept {
    if (session_) session_->pad_vibration.store(PackPadVibration(large_motor, small_motor), std::memory_order_relaxed);
}

void Client::SetPadLightBar(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
    if (session_) session_->pad_light_bar.store(PackPadLightBar(r, g, b), std::memory_order_relaxed);
}

void Client::ResetPadLightBar() noexcept {
    if (session_) session_->pad_light_bar.store(0, std::memory_order_relaxed);
}

void Client::ResetPadOrientation() noexcept {
    if (session_) session_->pad_orientation_resets.fetch_add(1, std::memory_order_relaxed);
}

} // namespace armgt

extern "C" {

void* armgt_client_create() {
    return new armgt::Client();
}

void armgt_client_destroy(void* handle) {
    delete static_cast<armgt::Client*>(handle);
}

int32_t armgt_client_connect(void* handle, const char* shm_path, uint32_t timeout_ms) {
    if (!handle || !shm_path) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->Connect(shm_path, timeout_ms));
}

void armgt_client_disconnect(void* handle) {
    if (handle) static_cast<armgt::Client*>(handle)->Disconnect();
}

int32_t armgt_client_map_backing(void* handle,
                                 uint32_t slot,
                                 uint64_t guest_vaddr,
                                 uint64_t size_bytes,
                                 uint64_t file_offset,
                                 uint32_t prot_flags,
                                 const char* posix_path) {
    if (!handle || !posix_path) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->MapBackingRegion(
        slot, guest_vaddr, size_bytes, file_offset, prot_flags, posix_path));
}

int32_t armgt_client_unmap_backing(void* handle, uint32_t slot) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->UnmapBackingRegion(slot));
}

int32_t armgt_client_invalidate_memory(void* handle, uint64_t guest_vaddr, uint64_t size_bytes) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(
        static_cast<armgt::Client*>(handle)->InvalidateMemory(guest_vaddr, size_bytes));
}

int32_t armgt_client_submit_dcb(void* handle, uint64_t dcb_gpu_addr, uint32_t dcb_size_bytes) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    armgt::CmdBufDesc desc{};
    desc.dcb_gpu_addr = dcb_gpu_addr;
    desc.dcb_size_bytes = dcb_size_bytes;
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->SubmitCommandBuffers(&desc, 1));
}

int32_t armgt_client_submit_buffers(void* handle, const armgt::CmdBufDesc* buffers, uint32_t count) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(
        static_cast<armgt::Client*>(handle)->SubmitCommandBuffers(buffers, count));
}

int32_t armgt_client_submit_and_flip(void* handle,
                                     const armgt::CmdBufDesc* buffers,
                                     uint32_t count,
                                     uint32_t video_out_handle,
                                     int32_t buffer_index,
                                     uint32_t flip_mode,
                                     int64_t flip_arg) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->SubmitAndFlipCommandBuffers(
        buffers, count, video_out_handle, buffer_index, flip_mode, flip_arg));
}

int32_t armgt_client_submit_done(void* handle) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->SubmitDone());
}

int32_t armgt_client_map_compute_queue(void* handle,
                                       uint32_t pipe_id,
                                       uint32_t queue_id,
                                       uint64_t ring_base_addr,
                                       uint64_t read_ptr_addr,
                                       uint32_t ring_size_dw) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->MapComputeQueue(
        pipe_id, queue_id, ring_base_addr, read_ptr_addr, ring_size_dw));
}

int32_t armgt_client_unmap_compute_queue(void* handle, uint32_t vqueue_id) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->UnmapComputeQueue(vqueue_id));
}

int32_t armgt_client_ding_dong(void* handle, uint32_t vqueue_id, uint32_t next_offs_dw) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(
        static_cast<armgt::Client*>(handle)->DingDong(vqueue_id, next_offs_dw));
}

int32_t armgt_client_video_out_open(void* handle, int32_t* out_vo_handle) {
    if (!handle || !out_vo_handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->VideoOutOpen(*out_vo_handle));
}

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
                                                int32_t* out_result_code) {
    if (!handle || !out_result_code) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->VideoOutRegisterBuffers(
        vo_handle, start_index, addresses, buffer_num, width, height, pitch, pixel_format,
        tiling_mode, *out_result_code));
}

int32_t armgt_client_video_out_submit_flip(void* handle,
                                           uint32_t vo_handle,
                                           int32_t buffer_index,
                                           int64_t flip_arg,
                                           uint32_t is_eop) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    return static_cast<int32_t>(static_cast<armgt::Client*>(handle)->VideoOutSubmitFlip(
        vo_handle, buffer_index, flip_arg, is_eop != 0));
}

int32_t armgt_client_guest_fault_read(void* handle,
                                      uint64_t guest_vaddr,
                                      uint64_t size_bytes,
                                      uint32_t* out_was_gpu_written) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    const auto res = static_cast<armgt::Client*>(handle)->GuestFaultRead(guest_vaddr, size_bytes);
    if (out_was_gpu_written) {
        *out_was_gpu_written = res.was_gpu_written ? 1u : 0u;
    }
    return static_cast<int32_t>(res.status);
}

int32_t armgt_client_guest_fault_write(void* handle,
                                       uint64_t guest_vaddr,
                                       uint64_t size_bytes,
                                       uint32_t* out_was_gpu_written) {
    if (!handle) return static_cast<int32_t>(armgt::Status::InvalidArg);
    const auto res = static_cast<armgt::Client*>(handle)->GuestFaultWrite(guest_vaddr, size_bytes);
    if (out_was_gpu_written) {
        *out_was_gpu_written = res.was_gpu_written ? 1u : 0u;
    }
    return static_cast<int32_t>(res.status);
}

int32_t armgt_client_poll_reverse(void* handle, armgt::ReversePacket* out_pkt) {
    if (!handle || !out_pkt) return 0;
    return static_cast<armgt::Client*>(handle)->PollReversePacket(*out_pkt) ? 1 : 0;
}

void armgt_client_ack_protect(void* handle, uint64_t seq) {
    if (handle) static_cast<armgt::Client*>(handle)->AckProtectSeq(seq);
}

} // extern "C"
