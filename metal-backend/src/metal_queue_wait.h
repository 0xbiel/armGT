#pragma once

#import <Metal/Metal.h>

#include <cstdint>

namespace armgt {

// An encoded wait orders later work in that command buffer. Another open buffer
// on the same queue may commit first and needs its own wait.
class MetalQueueWait {
    // Raster and side work can alternate while both buffers are open. Keep
    // their waits separate so returning to raster need not break its pass.
    struct Slot {
        __weak id<MTLCommandBuffer> commands = nil;
        std::uint64_t value = 0;
    } slots_[2];
    unsigned recent_ = 0;
    std::uint64_t completed_value_ = 0;

public:
    template <class BeforeWait>
    void Encode(id<MTLCommandBuffer> commands, id<MTLSharedEvent> event, std::uint64_t value,
                BeforeWait before_wait) {
        if (!event || !commands || value <= completed_value_) return;
        unsigned slot = recent_ ^ 1;
        if (slots_[recent_].commands == commands) {
            slot = recent_;
            if (value <= slots_[slot].value) return;
        } else if (value <= slots_[slot].value && slots_[slot].commands == commands) {
            recent_ = slot;
            return;
        }
        completed_value_ = event.signaledValue;
        if (value <= completed_value_) return;
        before_wait();
        [commands encodeWaitForEvent:event value:value];
        slots_[slot].commands = commands;
        slots_[slot].value = value;
        recent_ = slot;
    }
};

} // namespace armgt
