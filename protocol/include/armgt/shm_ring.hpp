#pragma once

#include "armgt/protocol.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <span>
#include <thread>
#ifdef __APPLE__
#include <os/os_sync_wait_on_address.h>
#endif

namespace armgt {

inline std::uint64_t MonotonicNowNs() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline void CpuRelax() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Initializes a freshly created/truncated SharedSessionLayout in-place.
inline void InitSharedSession(SharedSessionLayout* layout, std::uint32_t daemon_pid) noexcept {
    layout->magic = kProtocolMagic;
    layout->version = kProtocolVersion;
    layout->ring_capacity = static_cast<std::uint32_t>(kRingCapacity);
    layout->rev_ring_capacity = static_cast<std::uint32_t>(kReverseRingCapacity);
    layout->max_regions = static_cast<std::uint32_t>(kMaxBackingRegions);
    layout->daemon_pid = daemon_pid;
    layout->client_pid = 0;
    layout->ring_write_idx.store(0, std::memory_order_relaxed);
    layout->ring_read_idx.store(0, std::memory_order_relaxed);
    layout->rev_ring_write_idx.store(0, std::memory_order_relaxed);
    layout->rev_ring_read_idx.store(0, std::memory_order_relaxed);
    layout->protect_ack_seq.store(0, std::memory_order_relaxed);
    layout->daemon_wake_seq.store(0, std::memory_order_relaxed);
    layout->daemon_sleeping.store(0, std::memory_order_relaxed);
    layout->rev_waiter_sleeping.store(0, std::memory_order_relaxed);
    layout->rpc_waiter_sleeping.store(0, std::memory_order_relaxed);
    layout->rpc.state.store(static_cast<std::uint32_t>(RpcState::Idle), std::memory_order_relaxed);
    layout->rpc.status = 0;
    layout->rpc.request_seq = 0;
    layout->rpc.daemon_elapsed_ns = 0;
    for (std::size_t i = 0; i < kMaxBackingRegions; ++i) {
        layout->regions[i].active.store(0, std::memory_order_relaxed);
        layout->regions[i].generation = 0;
        layout->regions[i].guest_vaddr = 0;
        layout->regions[i].size_bytes = 0;
        layout->regions[i].file_offset = 0;
        layout->regions[i].prot_flags = 0;
        layout->regions[i].posix_path[0] = '\0';
    }
    layout->client_connected.store(0, std::memory_order_relaxed);
    layout->shutdown_requested.store(0, std::memory_order_relaxed);
    layout->daemon_ready.store(1, std::memory_order_release);
}

inline bool ValidateSharedSession(const SharedSessionLayout* layout) noexcept {
    if (!layout) return false;
    return layout->magic == kProtocolMagic &&
           layout->version == kProtocolVersion &&
           layout->ring_capacity == kRingCapacity &&
           layout->rev_ring_capacity == kReverseRingCapacity &&
           layout->max_regions == kMaxBackingRegions;
}

inline void WakeDaemonIfSleeping(SharedSessionLayout* layout) noexcept {
    layout->daemon_wake_seq.fetch_add(1, std::memory_order_seq_cst);
#ifdef __APPLE__
    if (layout->daemon_sleeping.load(std::memory_order_seq_cst) != 0) {
        os_sync_wake_by_address_any(&layout->daemon_wake_seq, sizeof(std::uint32_t),
                                    OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }
#endif
}

// A Metal completion can signal without writing a packet. Compare against
// the sequence sampled before polling, including across the final idle spins.
inline void WaitDaemonWake(SharedSessionLayout* layout, std::uint64_t timeout_ns,
                           std::uint32_t expected) noexcept {
    if (layout->daemon_wake_seq.load(std::memory_order_acquire) != expected) return;
#ifdef __APPLE__
    layout->daemon_sleeping.store(1, std::memory_order_seq_cst);
    const bool has_work =
        layout->ring_read_idx.load(std::memory_order_relaxed) !=
            layout->ring_write_idx.load(std::memory_order_seq_cst) ||
        layout->rpc.state.load(std::memory_order_seq_cst) ==
            static_cast<std::uint32_t>(RpcState::RequestReady) ||
        layout->daemon_wake_seq.load(std::memory_order_seq_cst) != expected;
    if (!has_work) {
        os_sync_wait_on_address_with_timeout(&layout->daemon_wake_seq, expected, sizeof(std::uint32_t),
                                             OS_SYNC_WAIT_ON_ADDRESS_SHARED, OS_CLOCK_MACH_ABSOLUTE_TIME,
                                             timeout_ns);
    }
    layout->daemon_sleeping.store(0, std::memory_order_relaxed);
#else
    std::this_thread::sleep_for(std::chrono::nanoseconds(timeout_ns));
#endif
}

inline void WakeReverseIfSleeping(SharedSessionLayout* layout) noexcept {
#ifdef __APPLE__
    if (layout->rev_waiter_sleeping.load(std::memory_order_seq_cst) != 0) {
        os_sync_wake_by_address_any(&layout->rev_ring_write_idx, sizeof(std::uint64_t),
                                    OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }
#else
    (void)layout;
#endif
}

inline void WaitReverseWake(SharedSessionLayout* layout, std::uint64_t timeout_ns) noexcept {
#ifdef __APPLE__
    const std::uint64_t expected = layout->rev_ring_write_idx.load(std::memory_order_acquire);
    if (expected != layout->rev_ring_read_idx.load(std::memory_order_relaxed)) return;
    layout->rev_waiter_sleeping.store(1, std::memory_order_seq_cst);
    if (layout->rev_ring_write_idx.load(std::memory_order_seq_cst) == expected) {
        os_sync_wait_on_address_with_timeout(&layout->rev_ring_write_idx, expected, sizeof(std::uint64_t),
                                             OS_SYNC_WAIT_ON_ADDRESS_SHARED, OS_CLOCK_MACH_ABSOLUTE_TIME,
                                             timeout_ns);
    }
    layout->rev_waiter_sleeping.store(0, std::memory_order_relaxed);
#else
    std::this_thread::sleep_for(std::chrono::nanoseconds(timeout_ns));
#endif
}

inline void WakeRpcWaiterIfSleeping(SharedSessionLayout* layout) noexcept {
#ifdef __APPLE__
    if (layout->rpc_waiter_sleeping.load(std::memory_order_seq_cst) != 0) {
        os_sync_wake_by_address_any(&layout->rpc.state, sizeof(std::uint32_t),
                                    OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }
#else
    (void)layout;
#endif
}

inline void WaitRpcResponse(SharedSessionLayout* layout, std::uint32_t expected_state,
                            std::uint64_t timeout_ns) noexcept {
#ifdef __APPLE__
    layout->rpc_waiter_sleeping.store(1, std::memory_order_seq_cst);
    if (layout->rpc.state.load(std::memory_order_seq_cst) == expected_state) {
        os_sync_wait_on_address_with_timeout(&layout->rpc.state, expected_state, sizeof(std::uint32_t),
                                             OS_SYNC_WAIT_ON_ADDRESS_SHARED, OS_CLOCK_MACH_ABSOLUTE_TIME,
                                             timeout_ns);
    }
    layout->rpc_waiter_sleeping.store(0, std::memory_order_relaxed);
#else
    (void)expected_state;
    std::this_thread::sleep_for(std::chrono::nanoseconds(timeout_ns));
#endif
}

inline void WakeSubmitDoneWaiterIfSleeping(SharedSessionLayout* layout) noexcept {
#ifdef __APPLE__
    if (layout->submit_done_waiter_sleeping.load(std::memory_order_seq_cst) != 0) {
        os_sync_wake_by_address_any(&layout->completed_submit_dones, sizeof(std::uint32_t),
                                    OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }
#else
    (void)layout;
#endif
}

inline void WaitSubmitDoneProgress(SharedSessionLayout* layout, std::uint32_t observed_count,
                                   std::uint64_t timeout_ns) noexcept {
#ifdef __APPLE__
    layout->submit_done_waiter_sleeping.store(1, std::memory_order_seq_cst);
    if (layout->completed_submit_dones.load(std::memory_order_seq_cst) == observed_count) {
        os_sync_wait_on_address_with_timeout(&layout->completed_submit_dones, observed_count,
                                             sizeof(std::uint32_t), OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                                             OS_CLOCK_MACH_ABSOLUTE_TIME, timeout_ns);
    }
    layout->submit_done_waiter_sleeping.store(0, std::memory_order_relaxed);
#else
    (void)layout;
    (void)observed_count;
    std::this_thread::sleep_for(std::chrono::nanoseconds(timeout_ns));
#endif
}

// Lock-free SPSC ring push (called by client producer).
inline bool RingTryPush(SharedSessionLayout* layout, const CommandPacket& pkt) noexcept {
    const std::uint64_t write = layout->ring_write_idx.load(std::memory_order_relaxed);
    const std::uint64_t read = layout->ring_read_idx.load(std::memory_order_acquire);
    if ((write - read) >= kRingCapacity) {
        return false;
    }
    layout->ring[write & kRingMask] = pkt;
    layout->ring_write_idx.store(write + 1, std::memory_order_release);
    WakeDaemonIfSleeping(layout);
    return true;
}

// Lock-free SPSC ring pop (called by arm64 daemon consumer).
inline bool RingTryPop(SharedSessionLayout* layout, CommandPacket& out) noexcept {
    const std::uint64_t read = layout->ring_read_idx.load(std::memory_order_relaxed);
    const std::uint64_t write = layout->ring_write_idx.load(std::memory_order_acquire);
    if (read == write) {
        return false;
    }
    out = layout->ring[read & kRingMask];
    layout->ring_read_idx.store(read + 1, std::memory_order_release);
    return true;
}

// Publish all packets together so a guest cannot see a partial set of ordered GPU effects.
inline bool ReverseRingTryPushBatch(SharedSessionLayout* layout,
                                    std::span<const ReversePacket> packets) noexcept {
    const std::uint64_t write = layout->rev_ring_write_idx.load(std::memory_order_relaxed);
    const std::uint64_t read = layout->rev_ring_read_idx.load(std::memory_order_acquire);
    const auto used = write - read;
    if (used > kReverseRingCapacity || packets.size() > kReverseRingCapacity - used) {
        return false;
    }
    for (std::size_t i = 0; i < packets.size(); ++i) {
        layout->rev_ring[(write + i) & kReverseRingMask] = packets[i];
    }
    layout->rev_ring_write_idx.store(write + packets.size(), std::memory_order_seq_cst);
    WakeReverseIfSleeping(layout);
    return true;
}

inline bool ReverseRingTryPush(SharedSessionLayout* layout, const ReversePacket& pkt) noexcept {
    return ReverseRingTryPushBatch(layout, {&pkt, 1});
}
// Lock-free reverse ring pop (called by guest consumer thread).
inline bool ReverseRingTryPop(SharedSessionLayout* layout, ReversePacket& out) noexcept {
    const std::uint64_t read = layout->rev_ring_read_idx.load(std::memory_order_relaxed);
    const std::uint64_t write = layout->rev_ring_write_idx.load(std::memory_order_acquire);
    if (read == write) {
        return false;
    }
    out = layout->rev_ring[read & kReverseRingMask];
    layout->rev_ring_read_idx.store(read + 1, std::memory_order_release);
    return true;
}

} // namespace armgt
