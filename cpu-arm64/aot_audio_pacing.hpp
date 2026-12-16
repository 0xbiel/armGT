#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace armgt::aot {

// Feedback for a single 48 kHz output port. Only the producer's high water
// mark changes. The device consumes the original samples at the original rate.
class AudioOutputPacing {
public:
    void Rendered(std::size_t available, std::uint32_t requested) {
        if (requested > available) {
            remaining_ = kRecovery;
        } else {
            remaining_ -= std::min(remaining_, requested);
        }
    }

    std::size_t QueueLimit(std::uint32_t packet_frames) const {
        const auto extra = std::min({packet_frames, kMaxExtra, remaining_ / kDecay});
        return std::size_t{packet_frames} * 2 + extra;
    }

private:
    static constexpr std::uint32_t kRecovery = 8 * 48000;
    static constexpr std::uint32_t kMaxExtra = 512;
    // Gradually return to the normal two-packet limit after the burst.
    static constexpr std::uint32_t kDecay = 256;
    std::uint32_t remaining_ = 0;
};

} // namespace armgt::aot
