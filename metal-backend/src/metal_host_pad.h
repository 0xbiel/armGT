#pragma once

#include "armgt/protocol.hpp"

#include <memory>

@class GCController;

namespace armgt {

// Motion, touchpad, rumble and light bar of the controller assigned to P1.
// Call from the main thread.
class HostPad {
public:
    HostPad();
    ~HostPad();
    HostPad(const HostPad&) = delete;
    HostPad& operator=(const HostPad&) = delete;

    // Buttons, motion and feedback share the same assignment.
    GCController* Controller(unsigned slot);

    // Current motion and touch; neutral without a controller.
    PadMotion Poll(std::uint32_t orientation_resets);
    void Apply(const PadFeedback& feedback);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace armgt
