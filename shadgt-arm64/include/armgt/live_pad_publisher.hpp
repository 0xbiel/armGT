#pragma once

#include "armgt/protocol.hpp"
#include "ryty_gpu/ryty_live_input_command.h"

#include <chrono>
#include <functional>
#include <optional>
#include <string>

namespace armgt {

class LivePadPublisher {
public:
    void Poll(const std::string& path, PadInput pad, const std::function<bool(const PadInput&)>& send);

private:
    std::optional<PadInput> last_pad;
    Ryty::InputControl::LiveInputCommand live_input;
    std::chrono::steady_clock::time_point live_release_at{};
    std::chrono::steady_clock::time_point next_input_poll{};
    std::uint64_t acknowledged_input = 0;
};

} // namespace armgt
