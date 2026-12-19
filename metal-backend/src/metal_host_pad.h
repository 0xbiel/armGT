#pragma once

#include "armgt/protocol.hpp"

#include <memory>

namespace armgt {

// Motion, touchpad, rumble and light bar of the first connected game controller.
// Call from the main thread.
class HostPad {
public:
    HostPad();
    ~HostPad();
    HostPad(const HostPad&) = delete;
    HostPad& operator=(const HostPad&) = delete;

    // Current motion and touch; neutral without a controller.
    PadMotion Poll(std::uint32_t orientation_resets);
    void Apply(const PadFeedback& feedback);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace armgt
