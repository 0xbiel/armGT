#pragma once
#include "common/types.h"
#include <atomic>
#include <vector>

namespace DebugStateType {
enum class QueueType { dcb, ccb, acb };
struct QueueDump {
    QueueType type{};
    u32 submit_num{};
    u32 num2{};
    std::vector<u32> data{};
    uintptr_t base_addr{};
};
} // namespace DebugStateType

class DebugStateImpl {
public:
    bool ShouldPauseInSubmit() const noexcept { return false; }
    void PauseGuestThreads() noexcept {}
    bool DumpingCurrentFrame() const noexcept { return false; }
    void PushQueueDump(DebugStateType::QueueDump) noexcept {}
    void IncGnmFrameNum() noexcept { frame_num_.fetch_add(1, std::memory_order_relaxed); }
    u32 GetFrameNum() const noexcept { return frame_num_.load(std::memory_order_relaxed); }

private:
    std::atomic<u32> frame_num_{0};
};

inline DebugStateImpl DebugState;
