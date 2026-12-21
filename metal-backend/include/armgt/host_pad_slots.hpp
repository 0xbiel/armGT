#pragma once

#include <algorithm>
#include <array>
#include <string_view>

namespace armgt {

// Keep a connected pad in its player slot when macOS reorders devices or
// the other pad disconnects. Controller IDs are local to the renderer.
template<class Pad>
struct HostPadSlots {
    std::array<Pad, 4> players{};

    template<class Category>
    void Update(std::array<Pad, 4> connected, bool reversed, std::string_view primary, Category category) {
        for (auto& pad : players) {
            if (!pad) continue;
            const auto it = std::find(connected.begin(), connected.end(), pad);
            if (it == connected.end()) pad = {};
            else *it = {};
        }
        // The helper can discover different controller models in the opposite
        // order. Identical models use the connection order shown in the UI.
        if (!players[0] && !players[1] && !primary.empty() && connected[0]) {
            // The launcher only supplies a hint for two distinct models.
            // One may appear before the other during discovery.
            reversed = category(connected[0]) != primary;
        }
        for (const auto& pad : connected) {
            if (!pad) continue;
            for (unsigned i = 0; i < players.size(); ++i) {
                auto& slot = players[reversed && i < 2 ? 1 - i : i];
                if (!slot) { slot = pad; break; }
            }
        }
    }
};

} // namespace armgt
