#pragma once

#include "common/debug.h"
#include "core/libraries/videoout/video_out.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <vector>

namespace Libraries::VideoOut {

// NOTE: buffer_labels is placed FIRST (offset 0) so that when VideoOutPort is placement-new'd
// at the start of armGT's 1:1 shared scratch region (slot kMaxBackingRegions - 1),
// port->buffer_labels.data() lives at the exact same 64-bit VA in both guest and armgt-daemon!
struct VideoOutPort {
    std::array<u64, MaxDisplayBuffers> buffer_labels{};
    static_assert(sizeof(buffer_labels[0]) == 8u);
    u8 reserved_header[128]{};
    struct SharedFlipHeader {
        u64 flip_count;
        s64 flip_arg;
        s32 current_buffer;
        s32 flip_pending_num;
    } shared_flip_hdr{};

    SceVideoOutResolutionStatus resolution{};
    std::array<VideoOutBuffer, MaxDisplayBuffers> buffer_slots{};
    std::array<BufferAttributeGroup, MaxDisplayBufferGroups> groups{};
    FlipStatus flip_status{};
    SceVideoOutVblankStatus vblank_status{};
    std::vector<Kernel::OrbisKernelEqueue> flip_events;
    std::vector<Kernel::OrbisKernelEqueue> vblank_events;
    std::mutex vo_mutex;
    std::mutex port_mutex;
    std::condition_variable vo_cv;
    std::condition_variable vblank_cv;
    int flip_rate = 0;
    int prev_index = -1;
    bool is_open = false;
    bool is_hdr = false;

    s32 FindFreeGroup() const {
        s32 index = 0;
        while (index < static_cast<s32>(groups.size()) && groups[index].is_occupied) {
            index++;
        }
        return index;
    }

    bool IsVoLabel(const u64* address) const {
        const u64* start = &buffer_labels[0];
        const u64* end = &buffer_labels[MaxDisplayBuffers - 1];
        return address >= start && address <= end;
    }

    void SignalVoLabel() {
        std::scoped_lock lk{vo_mutex};
        vo_cv.notify_all();
    }

    [[nodiscard]] int NumRegisteredBuffers() const {
        return static_cast<int>(std::count_if(
            buffer_slots.cbegin(), buffer_slots.cend(),
            [](const auto& buffer) { return buffer.group_index != -1; }));
    }
};

struct ServiceThreadParams {
    u32 unknown;
    bool set_priority;
    u32 priority;
    bool set_affinity;
    u64 affinity;
};

class VideoOutDriver {
public:
    VideoOutDriver(u32 width, u32 height);
    ~VideoOutDriver();

    int Open(const ServiceThreadParams* params);
    void Close(s32 handle);
    VideoOutPort* GetPort(s32 handle);
    int RegisterBuffers(VideoOutPort* port, s32 startIndex, void* const* addresses, s32 bufferNum,
                        const BufferAttribute* attribute);
    int UnregisterBuffers(VideoOutPort* port, s32 attributeIndex);
    int ChangeBufferAttribute(VideoOutPort* port, s32 bufferIndex,
                              const BufferAttribute* attribute);
    bool SubmitFlip(VideoOutPort* port, s32 index, s64 flip_arg, bool is_eop = false);

private:
    VideoOutPort* main_port_ = nullptr;
    bool port_in_shared_scratch_ = false;
};

} // namespace Libraries::VideoOut
