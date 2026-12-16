#pragma once

#import <Metal/Metal.h>

#include <cstdint>

namespace armgt {

// An encoded wait orders later work in that command buffer. Another open buffer
// on the same queue may commit first and needs its own wait.
class MetalQueueWait {
    __weak id<MTLCommandBuffer> last_commands_ = nil;
    std::uint64_t last_value_ = 0;
    std::uint64_t completed_value_ = 0;

public:
    template <class BeforeWait>
    void Encode(id<MTLCommandBuffer> commands, id<MTLSharedEvent> event, std::uint64_t value,
                BeforeWait before_wait) {
        if (!event || !commands || value <= completed_value_) return;
        if (value <= last_value_ && last_commands_ == commands) return;
        completed_value_ = event.signaledValue;
        if (value <= completed_value_) return;
        before_wait();
        [commands encodeWaitForEvent:event value:value];
        last_commands_ = commands;
        last_value_ = value;
    }
};

} // namespace armgt
