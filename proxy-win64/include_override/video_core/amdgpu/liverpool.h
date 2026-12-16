#pragma once
#include "common/slot_vector.h"
#include "common/types.h"
#include <span>

namespace Libraries::VideoOut {
struct VideoOutPort;
}

namespace AmdGpu {

struct Liverpool {
    static constexpr u32 GfxQueueId = 0u;
    static constexpr u32 NumGfxRings = 1u;
    static constexpr u32 NumComputePipes = 7u;
    static constexpr u32 NumQueuesPerPipe = 8u;
    static constexpr u32 NumComputeRings = NumComputePipes * NumQueuesPerPipe;
    static constexpr u32 NumTotalQueues = NumGfxRings + NumComputeRings;

    struct AscQueue {
        VAddr map_addr{};
        u32* read_addr{};
        u32 ring_size_dw{};
        u32 pipe_id{};
    };

    class AscQueues {
    public:
        Common::SlotId Insert(VAddr ring, u32* read, u32 size, u32 pipe);
        void Erase(Common::SlotId slot);
        AscQueue& operator[](Common::SlotId slot) { return slots[slot]; }

    private:
        Common::SlotVector<AscQueue> slots{NumComputeRings};
    } asc_queues;

    Liverpool();
    ~Liverpool();

    void SubmitGfx(std::span<const u32> dcb, std::span<const u32> ccb);
    void SubmitAsc(u32 gnm_vqid, std::span<const u32> acb);
    void SubmitDone() noexcept;
    bool IsGpuIdle() const noexcept;
    void ReserveCopyBufferSpace() noexcept {}
    void SetVoPort(Libraries::VideoOut::VideoOutPort*) noexcept {}
};

} // namespace AmdGpu
