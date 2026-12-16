#include "armgt/client.hpp"
#include "armgt/renderer_bridge.hpp"
#include "armgt/shm_ring.hpp"
#include "test_check.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" volatile std::uint32_t armgt_bridge_idle_busy_us;

using namespace armgt;

namespace {

struct QueuedFlipTarget : IRendererTarget {
    void SubmitGfx(const std::uint32_t*, std::uint32_t, const std::uint32_t*, std::uint32_t) override {}
    void SubmitDone() override {}
    void MapComputeQueue(std::uint32_t, std::uint32_t, std::uint64_t, std::uint64_t, std::uint32_t) override {}
    void UnmapComputeQueue(std::uint32_t) override {}
    void DingDong(std::uint32_t, std::uint32_t) override {}
    int VideoOutOpen() override { return 1; }
    int VideoOutRegisterBuffers(int, int, const std::uint64_t*, int, std::uint32_t, std::uint32_t,
                                std::uint32_t, std::uint32_t, std::uint32_t) override { return 0; }
    bool VideoOutSubmitFlip(int, int, std::int64_t, bool) override {
        ARMGT_CHECK(false);
        return false;
    }
    std::optional<Status> QueueVideoOutFlip(const VideoOutFlipPayload& flip) override {
        ARMGT_CHECK(!queued);
        queued = flip;
        return Status::Ok;
    }
    void HandleGuestFault(std::uint64_t, std::uint64_t, bool) override {}

    std::optional<VideoOutFlipPayload> queued;
};

struct CompletionBeforeSleep final : QueuedFlipTarget {
    std::function<void()> pending;
    std::atomic<bool> stop{false};
    mutable std::uint64_t fired_at = 0;
    std::uint64_t observed_at = 0;

    void SetCompletionWakeCallback(std::function<void()> cb) override {
        // A submitted command buffer owns a copy even after the callback is cleared.
        if (cb) pending = std::move(cb);
    }
    bool HasInFlightWork() const override {
        // A Metal completion lands after the last poll but before the wait is armed.
        if (!fired_at) {
            fired_at = MonotonicNowNs();
            pending();
        }
        return true;
    }
    bool PollCompletions() override {
        if (!fired_at) return false;
        observed_at = MonotonicNowNs();
        stop = true;
        return true;
    }
};

void CheckCompletionWake(RendererBridge& bridge, SharedSessionLayout& session) {
    CompletionBeforeSleep target;
    bridge.SetTarget(&target);
    const auto old_busy_us = armgt_bridge_idle_busy_us;
    armgt_bridge_idle_busy_us = 2'000'000;
    const auto before = session.daemon_wake_seq.load();
    bridge.RunLoop(target.stop);
    armgt_bridge_idle_busy_us = old_busy_us;
    bridge.SetTarget(nullptr);
    ARMGT_CHECK(target.fired_at && target.observed_at >= target.fired_at);
    ARMGT_CHECK(session.daemon_wake_seq.load() == before + 1);
    ARMGT_CHECK(target.observed_at - target.fired_at < 1'000'000'000);
    // The old command buffer must no longer access the session after loop exit.
    target.pending();
    ARMGT_CHECK(session.daemon_wake_seq.load() == before + 1);
}

// A fault may wait on GPU work for much of a frame. A producer on a
// different thread can queue the next compute command during that wait.
// The daemon still has to finish the fault before executing the command.
struct FaultTarget final : QueuedFlipTarget {
    explicit FaultTarget(Client& sender) : client(sender) {}

    void HandleGuestFault(std::uint64_t va, std::uint64_t size, bool write) override {
        ARMGT_CHECK(va == 0x10000 && size == 0x4000);
        ARMGT_CHECK(completed == executed && write == (completed == 1));
        auto pushed = std::async(std::launch::async, [&] { return client.DingDong(1, completed + 1); });
        ARMGT_CHECK(pushed.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        ARMGT_CHECK(pushed.get() == Status::Ok);
        ++completed;
    }
    void DingDong(std::uint32_t queue, std::uint32_t offset) override {
        ARMGT_CHECK(queue == 1 && offset == completed && offset == executed + 1);
        ++executed;
    }

    Client& client;
    unsigned completed = 0;
    unsigned executed = 0;
};

void CheckSubmitDuringFault() {
    char path[] = "/tmp/armgt_submit_during_fault_XXXXXX";
    const int fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0);
    ::close(fd);
    RendererBridge bridge;
    DaemonConfig config{};
    config.shm_path = path;
    config.backend = "metal";
    ARMGT_CHECK(bridge.Start(config) == Status::Ok);
    Client client;
    FaultTarget target{client};
    bridge.SetTarget(&target);
    std::atomic<bool> stop = false;
    std::thread worker([&] { bridge.RunLoop(stop); });
    ARMGT_CHECK(client.Connect(path) == Status::Ok);
    ::unlink(path);
    ARMGT_CHECK(client.GuestFaultRead(0x10000, 0x4000).status == Status::Ok);
    ARMGT_CHECK(client.GuestFaultWrite(0x10000, 0x4000).status == Status::Ok);
    TelemetrySnapshot stats{};
    ARMGT_CHECK(client.QueryStats(stats) == Status::Ok && stats.fault_rpcs == 2 && stats.dingdong_calls == 2);
    client.Disconnect();
    stop = true;
    worker.join();
    bridge.SetTarget(nullptr);
    ARMGT_CHECK(target.executed == 2);
}

struct MailboxOrderingTarget final : QueuedFlipTarget {
    static constexpr std::uint64_t address = 0xf401d97178ull;
    static constexpr std::uint32_t bytes = 0x4000;
    MailboxOrderingTarget(SharedSessionLayout& shared, RendererBridge& owner)
        : session(shared), bridge(owner), memory(owner.Memory()) {}

    bool PollCompletions() override {
        const auto state = static_cast<RpcState>(session.rpc.state.load());
        if (state == RpcState::RequestReady) ++polls_while_pending;
        if (state != RpcState::Idle) return false;
        CommandPacket asc{};
        asc.opcode = Opcode::DingDong;
        for (unsigned i = 1; i <= 64; ++i) {
            asc.seq = asc.payload.compute.next_offs_dw = i;
            ARMGT_CHECK(RingTryPush(&session, asc));
        }
        auto& rpc = session.rpc;
        rpc.request_seq = rpc.request.seq = 65;
        rpc.request.opcode = Opcode::InvalidateMemory;
        rpc.request.payload.fault.guest_vaddr = address;
        rpc.request.payload.fault.size_bytes = bytes;
        rpc.state.store(static_cast<std::uint32_t>(RpcState::RequestReady));
        // A new doorbell can be queued while the mailbox still has an earlier request.
        asc.seq = asc.payload.compute.next_offs_dw = 66;
        ARMGT_CHECK(RingTryPush(&session, asc));
        return true;
    }
    void DingDong(std::uint32_t, std::uint32_t offset) override {
        if (offset == 66) {
            ARMGT_CHECK(invalidated && !memory.IsRangeGpuWritten(address, bytes));
            ARMGT_CHECK(session.rpc.state.load() == static_cast<std::uint32_t>(RpcState::ResponseReady));
        } else {
            ARMGT_CHECK(!synchronized && offset == ++older_doorbells);
            ARMGT_CHECK(bridge.ComputeDoorbellPending() == (offset < 64));
        }
    }
    void SynchronizeGuestMemory() override {
        ARMGT_CHECK(older_doorbells == 64);
        synchronized = true;
    }
    void HandleGuestFault(std::uint64_t va, std::uint64_t size, bool write) override {
        ARMGT_CHECK(va == address && size == bytes && write && synchronized);
        ARMGT_CHECK(memory.IsRangeGpuWritten(va, size));
        ARMGT_CHECK(session.rpc.state.load() == static_cast<std::uint32_t>(RpcState::RequestReady));
        invalidated = true;
    }

    SharedSessionLayout& session;
    RendererBridge& bridge;
    GuestMemoryMap& memory;
    unsigned older_doorbells = 0;
    unsigned polls_while_pending = 0;
    bool synchronized = false;
    bool invalidated = false;
};

void CheckLateDoorbellOrdering() {
    char path[] = "/tmp/armgt_mailbox_ordering_XXXXXX";
    int fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0);
    RendererBridge bridge;
    DaemonConfig config{};
    config.shm_path = path;
    config.backend = "metal";
    config.max_ops = 66;
    ARMGT_CHECK(bridge.Start(config) == Status::Ok);
    auto* session = static_cast<SharedSessionLayout*>(
        ::mmap(nullptr, sizeof(SharedSessionLayout), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    ARMGT_CHECK(session != MAP_FAILED);
    ::close(fd);
    ::unlink(path);
    MailboxOrderingTarget target{*session, bridge};
    target.memory.MarkGpuWritten(target.address, target.bytes);
    bridge.SetTarget(&target);
    std::atomic<bool> stop = false;
    bridge.RunLoop(stop);
    ARMGT_CHECK(target.invalidated && session->rpc.status == static_cast<std::int32_t>(Status::Ok));
    ARMGT_CHECK(target.polls_while_pending == 0);
    ARMGT_CHECK(::munmap(session, sizeof(*session)) == 0);
}

void CheckRegionBatchOrdering() {
    char name[] = "/tmp/armgt_region_ordering_XXXXXX";
    const int fd = ::mkstemp(name);
    ARMGT_CHECK(fd >= 0);
    RendererBridge bridge;
    DaemonConfig config{};
    config.shm_path = name;
    config.backend = "metal";
    config.max_ops = 1;
    ARMGT_CHECK(bridge.Start(config) == Status::Ok);
    auto* session = static_cast<SharedSessionLayout*>(
        ::mmap(nullptr, sizeof(SharedSessionLayout), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    ARMGT_CHECK(session != MAP_FAILED);
    ::close(fd);
    ::unlink(name);
    char path[] = "/tmp/armgt_regions_XXXXXX";
    const int backing = ::mkstemp(path);
    constexpr auto page = kPs4PageSize;
    constexpr std::uint64_t va = 0x210000000;
    ARMGT_CHECK(backing >= 0 && ::ftruncate(backing, 4 * page) == 0);
    for (unsigned i = 0; i < 4; ++i) {
        ARMGT_CHECK(::pwrite(backing, &i, sizeof(i), i * page) == sizeof(i));
    }
    ::close(backing);
    struct Event {
        char op;
        std::uint64_t addr, bytes;
        bool operator==(const Event&) const = default;
    };
    struct Target final : QueuedFlipTarget {
        GuestMemoryMap& memory;
        std::vector<Event> events;
        explicit Target(GuestMemoryMap& m) : memory(m) {}
        void SynchronizeGuestMemoryRange(std::uint64_t addr, std::uint64_t size, bool fresh) override {
            events.push_back({fresh ? 'F' : 'S', addr, size});
        }
        void NotifyMapMemory(std::uint64_t addr, std::uint64_t size) override {
            ARMGT_CHECK(memory.IsValidMapping(addr, size));
            events.push_back({'M', addr, size});
        }
        void NotifyUnmapMemory(std::uint64_t addr, std::uint64_t size) override {
            ARMGT_CHECK(memory.IsValidMapping(addr, size));
            events.push_back({'U', addr, size});
        }
    } target{bridge.Memory()};
    bridge.SetTarget(&target);
    auto& rpc = session->rpc;
    auto& batch = rpc.request.payload.regions;
    batch = {};
    for (unsigned i = 0; i < 3; ++i) {
        auto& d = session->regions[7 - i];
        d.guest_vaddr = va + (i + (i == 2)) * page;
        d.size_bytes = page;
        d.file_offset = (3 - i) * page;
        d.prot_flags = 3;
        std::strcpy(d.posix_path, path);
        batch.slots[batch.count++] = 7 - i;
    }
    const auto run = [&](Opcode op, Status expected) {
        target.events.clear();
        rpc.request.opcode = op;
        rpc.request.seq = ++rpc.request_seq;
        rpc.state.store(static_cast<std::uint32_t>(RpcState::RequestReady));
        std::atomic<bool> stop{false};
        bridge.RunLoop(stop);
        ARMGT_CHECK(rpc.state.load() == static_cast<std::uint32_t>(RpcState::ResponseReady));
        ARMGT_CHECK(rpc.status == static_cast<std::int32_t>(expected));
    };
    batch.slots[2] = kMaxBackingRegions;
    run(Opcode::MapBackingRegions, Status::InvalidArg);
    ARMGT_CHECK(target.events.empty() && bridge.Memory().ActiveRegionCount() == 0);
    batch.slots[2] = 5;
    run(Opcode::MapBackingRegions, Status::Ok);
    const std::vector<Event> maps{{'F', va, 2 * page}, {'M', va, 2 * page},
                                  {'F', va + 3 * page, page}, {'M', va + 3 * page, page}};
    ARMGT_CHECK(target.events == maps);
    for (unsigned i = 0; i < 4; ++i) {
        unsigned value = 0;
        const bool ok = bridge.Memory().ReadNonFaulting(va + i * page, &value, sizeof(value));
        ARMGT_CHECK(i == 2 ? !ok : (ok && value == (i == 3 ? 1 : 3 - i)));
    }
    run(Opcode::UnmapBackingRegions, Status::Ok);
    const std::vector<Event> unmaps{{'S', va, 2 * page}, {'U', va, 2 * page},
                                    {'S', va + 3 * page, page}, {'U', va + 3 * page, page}};
    ARMGT_CHECK(target.events == unmaps && bridge.Memory().ActiveRegionCount() == 0);
    session->regions[6].file_offset = 4 * page;
    run(Opcode::MapBackingRegions, Status::IoError);
    const std::vector<Event> prefix{{'F', va, 2 * page}, {'M', va, page}};
    ARMGT_CHECK(target.events == prefix && bridge.Memory().ActiveRegionCount() == 1);
    run(Opcode::UnmapBackingRegions, Status::Ok);
    ARMGT_CHECK(bridge.Memory().ActiveRegionCount() == 0);
    bridge.SetTarget(nullptr);
    ARMGT_CHECK(::munmap(session, sizeof(*session)) == 0);
    ::unlink(path);
}

}

int main() {
    CheckSubmitDuringFault();
    CheckLateDoorbellOrdering();
    CheckRegionBatchOrdering();
    char path[] = "/tmp/armgt_video_out_sync_XXXXXX";
    const int fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0);
    RendererBridge bridge;
    DaemonConfig config{};
    config.shm_path = path;
    config.backend = "metal";
    config.max_ops = 2;
    ARMGT_CHECK(bridge.Start(config) == Status::Ok);
    auto* session = static_cast<SharedSessionLayout*>(
        ::mmap(nullptr, sizeof(SharedSessionLayout), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    ARMGT_CHECK(session != MAP_FAILED && ValidateSharedSession(session));
    CheckCompletionWake(bridge, *session);
    ARMGT_CHECK(!bridge.ComputeDoorbellPending());
    CommandPacket next{};
    next.opcode = Opcode::SubmitDone;
    ARMGT_CHECK(RingTryPush(session, next));
    next.opcode = Opcode::DingDong;
    ARMGT_CHECK(RingTryPush(session, next));
    ARMGT_CHECK(!bridge.ComputeDoorbellPending());
    ARMGT_CHECK(RingTryPop(session, next) && next.opcode == Opcode::SubmitDone);
    ARMGT_CHECK(bridge.ComputeDoorbellPending());
    ARMGT_CHECK(RingTryPop(session, next) && next.opcode == Opcode::DingDong);
    ARMGT_CHECK(!bridge.ComputeDoorbellPending());
    session->version = kProtocolVersion - 1;
    ARMGT_CHECK(!ValidateSharedSession(session));
    session->version = kProtocolVersion;
    ::close(fd);
    ::unlink(path);
#ifdef ARMGT_HAS_LEGACY_VULKAN
    ARMGT_CHECK(!bridge.Vulkan().IsInitialized());
#endif

    constexpr std::uint64_t lock = 0x7200100008ull;
    constexpr RendererBridge::GuestLabelWrite label{0x7200120000ull, 0x135789u};
    for (std::size_t i = 0; i < kReverseRingCapacity - 2; ++i) {
        ARMGT_CHECK(ReverseRingTryPush(session, {}));
    }
    ARMGT_CHECK(!bridge.TryEmitGraphicsFlip(lock, label, true));
    ARMGT_CHECK(session->rev_ring_write_idx.load() == kReverseRingCapacity - 2);
    ReversePacket packet{};
    for (std::size_t i = 0; i < kReverseRingCapacity - 2; ++i) {
        ARMGT_CHECK(ReverseRingTryPop(session, packet));
        ARMGT_CHECK(packet.opcode == ReverseOpcode::None);
    }

    ARMGT_CHECK(bridge.TryEmitGraphicsFlip(lock, label, true));
    constexpr VideoOutFlipPayload first{1, 1, -0x0123456789abcdll, 1};
    constexpr VideoOutFlipPayload second{1, 3, 0x123456789abcde0ll, 0};
    ARMGT_CHECK(bridge.TryEmitFlipCompleted(first));
    ARMGT_CHECK(bridge.TryEmitFlipCompleted(second));

    std::uint64_t next_sequence = 1;
    const auto pop = [&](ReverseOpcode opcode) {
        ARMGT_CHECK(ReverseRingTryPop(session, packet));
        ARMGT_CHECK(packet.seq == next_sequence++);
        ARMGT_CHECK(packet.opcode == opcode);
    };
    const auto expect_label = [&](std::uint64_t address, std::uint32_t expected) {
        pop(ReverseOpcode::GuestWriteBack);
        const auto& write = packet.payload.writeback;
        ARMGT_CHECK(write.guest_vaddr == address && write.size_bytes == sizeof(expected));
        ARMGT_CHECK(packet.flags == (address == lock ? kReverseVideoOutLabelLock : 0));
        std::uint32_t value;
        std::memcpy(&value, write.bytes, sizeof(value));
        ARMGT_CHECK(value == expected);
    };
    const auto expect_irq = [&](GraphicsInterrupt irq) {
        pop(ReverseOpcode::GuestEqueueTrigger);
        ARMGT_CHECK(packet.payload.equeue.eq_handle == kGpuIrqForwardEqueue);
        ARMGT_CHECK(packet.payload.equeue.ident == static_cast<std::uint64_t>(irq));
        ARMGT_CHECK(packet.payload.equeue.data ==
                     (irq == GraphicsInterrupt::Flip ? static_cast<std::int64_t>(lock) : 0));
    };
    expect_label(lock, 1);
    expect_irq(GraphicsInterrupt::Flip);
    expect_label(label.address, label.value);
    expect_irq(GraphicsInterrupt::EndOfPipe);
    for (auto expected : {first, second}) {
        pop(ReverseOpcode::VideoOutFlipCompleted);
        const auto& completed = packet.payload.video_flip;
        ARMGT_CHECK(completed.handle == expected.handle &&
                    completed.buffer_index == expected.buffer_index &&
                    completed.flip_arg == expected.flip_arg && completed.is_eop == expected.is_eop);
    }
    for (std::size_t i = 0; i < kReverseRingCapacity; ++i) {
        ARMGT_CHECK(ReverseRingTryPush(session, {}));
    }
    ARMGT_CHECK(!bridge.TryEmitQueuedFlipResult(second, Status::Unsupported));
    for (std::size_t i = 0; i < kReverseRingCapacity; ++i) {
        ARMGT_CHECK(ReverseRingTryPop(session, packet));
        ARMGT_CHECK(packet.opcode == ReverseOpcode::None);
    }
    ARMGT_CHECK(bridge.TryEmitQueuedFlipResult(second, Status::Unsupported));
    pop(ReverseOpcode::VideoOutFlipRejected);
    ARMGT_CHECK(packet.flags == static_cast<std::uint32_t>(Status::Unsupported));
    ARMGT_CHECK(packet.payload.video_flip.flip_arg == second.flip_arg &&
                packet.payload.video_flip.buffer_index == second.buffer_index);
    ARMGT_CHECK(!ReverseRingTryPop(session, packet));

    ARMGT_CHECK(bridge.TryEmitGraphicsFlip(lock, std::nullopt, false));
    expect_label(lock, 1);
    expect_irq(GraphicsInterrupt::Flip);
    ARMGT_CHECK(bridge.TryEmitVideoOutVblank());
    pop(ReverseOpcode::GuestEqueueTrigger);
    ARMGT_CHECK(packet.payload.equeue.eq_handle == -3 &&
                packet.payload.equeue.ident == 0x7 &&
                packet.payload.equeue.filter == -13);
    ARMGT_CHECK(!ReverseRingTryPop(session, packet));
    QueuedFlipTarget target;
    bridge.SetTarget(&target);
    CommandPacket request{};
    request.opcode = Opcode::VideoOutSubmitFlip;
    request.payload.video_flip = second;
    ARMGT_CHECK(RingTryPush(session, request));
    const auto get_flip_count = [&] {
        session->rpc.request.opcode = Opcode::VideoOutGetFlipStatus;
        session->rpc.state.store(static_cast<std::uint32_t>(RpcState::RequestReady));
        std::atomic<bool> stop = false;
        bridge.RunLoop(stop);
        ARMGT_CHECK(session->rpc.state.load() == static_cast<std::uint32_t>(RpcState::ResponseReady));
        return session->rpc.response.flip_status.flip_count;
    };
    ARMGT_CHECK(get_flip_count() == 0 && target.queued && target.queued->flip_arg == second.flip_arg);
    ARMGT_CHECK(!ReverseRingTryPop(session, packet));
    ARMGT_CHECK(bridge.TryEmitQueuedFlipResult(*target.queued, Status::Ok));
    pop(ReverseOpcode::VideoOutFlipCompleted);
    ARMGT_CHECK(get_flip_count() == 1 && session->rpc.response.flip_status.flip_arg == second.flip_arg);
    bridge.SetTarget(nullptr);

    ARMGT_CHECK(::munmap(session, sizeof(SharedSessionLayout)) == 0);
}
