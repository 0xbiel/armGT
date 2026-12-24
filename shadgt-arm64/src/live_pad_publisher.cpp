#include "armgt/live_pad_publisher.hpp"
#include "core/libraries/pad/pad.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>

namespace armgt {
namespace {
std::uint32_t PadButton(Ryty::InputControl::LiveButton button) {
    using Live = Ryty::InputControl::LiveButton;
    using Orbis = Libraries::Pad::OrbisPadButtonDataOffset;
    switch (button) {
    case Live::Up: return static_cast<std::uint32_t>(Orbis::Up);
    case Live::Down: return static_cast<std::uint32_t>(Orbis::Down);
    case Live::Left: return static_cast<std::uint32_t>(Orbis::Left);
    case Live::Right: return static_cast<std::uint32_t>(Orbis::Right);
    case Live::Cross: return static_cast<std::uint32_t>(Orbis::Cross);
    case Live::Circle: return static_cast<std::uint32_t>(Orbis::Circle);
    case Live::Options: return static_cast<std::uint32_t>(Orbis::Options);
    // Test scripts have no Triangle action: this lets them reverse the car.
    case Live::L1:
        if (static const bool triangle = std::getenv("ARMGT_LIVE_L1_IS_TRIANGLE") != nullptr; triangle) {
            return static_cast<std::uint32_t>(Orbis::Triangle);
        }
        return static_cast<std::uint32_t>(Orbis::L1);
    case Live::R1: return static_cast<std::uint32_t>(Orbis::R1);
    case Live::L2: return static_cast<std::uint32_t>(Orbis::L2);
    case Live::R2: return static_cast<std::uint32_t>(Orbis::R2);
    }
    return 0;
}

void ApplyLiveInput(PadInput& pad, const Ryty::InputControl::LiveInputCommand& command) {
    using Ryty::InputControl::LiveButton;
    using Ryty::InputControl::LiveInputKind;
    if (command.kind == LiveInputKind::Steer || command.kind == LiveInputKind::Drive) {
        pad.sticks[0] = command.axis;
    }
    if (command.kind == LiveInputKind::Button) {
        if (command.button == LiveButton::L2) {
            pad.l2 = std::max(pad.l2, command.trigger_value);
        } else if (command.button == LiveButton::R2) {
            pad.r2 = std::max(pad.r2, command.trigger_value);
        } else {
            pad.buttons |= PadButton(command.button);
        }
    } else if (command.kind == LiveInputKind::Drive) {
        pad.r2 = std::max(pad.r2, command.trigger_value);
    }
    if (pad.l2 != 0) pad.buttons |= PadButton(LiveButton::L2);
    if (pad.r2 != 0) pad.buttons |= PadButton(LiveButton::R2);
}
} // namespace

void LivePadPublisher::Poll(const std::string& path, PadInput pad,
                            const std::function<bool(const PadInput&)>& send) {
    const auto now = std::chrono::steady_clock::now();
    if (!path.empty() && now >= next_input_poll) {
        next_input_poll = now + std::chrono::milliseconds(50);
        using namespace Ryty::InputControl;
        std::array<char, MaxLiveInputCommandBytes + 1> text{};
        std::ifstream file(path, std::ios::binary);
        file.read(text.data(), text.size());
        LiveInputCommand command{};
        std::string_view error;
        if (ParseLiveInputCommand({text.data(), static_cast<std::size_t>(file.gcount())},
                                  live_input.sequence, command, error) &&
            (command.kind == LiveInputKind::Button || command.kind == LiveInputKind::Steer ||
             command.kind == LiveInputKind::Drive)) {
            live_input = command;
            live_release_at = now + std::chrono::milliseconds(command.hold_ms);
        }
    }

    const bool applying_live = now < live_release_at;
    if (applying_live) ApplyLiveInput(pad, live_input);
    if (last_pad != pad) {
        if (!send(pad)) return;
        last_pad = pad;
    }

    if (applying_live && live_input.sequence != acknowledged_input) {
        std::ofstream ack(path + ".ack", std::ios::binary | std::ios::trunc);
        ack << live_input.sequence << '\n';
        ack.close();
        if (ack) acknowledged_input = live_input.sequence;
    }
}

} // namespace armgt
