#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace armgt {

// What the Mac keyboard presses on the virtual DualShock 4. Keys are macOS virtual key codes,
// so they name positions and don't depend on the keyboard layout.
// ARMGT_KEYS uses the same format as kDefaultKeys. The launcher's KeyMap.swift has a copy of it.
inline constexpr std::string_view kDefaultKeys =
    "up=126;down=125;left=123;right=124;cross=36,76,49,6,40;circle=53,51,7,37;square=8,38;triangle=9,34;"
    "l1=12,32;r1=14,31;l2=18,58;r2=20,15,56;l3=3;r3=5;options=48,46,35;touchpad=17,45;"
    "stickup=13;stickdown=1;stickleft=0;stickright=2";

struct HostKeys {
    struct Action {
        std::string_view name;
        std::uint32_t button; // OrbisPadButtonDataOffset
    };
    static constexpr std::array<Action, 20> kActions{{
        {"up", 0x10},       {"down", 0x40},        {"left", 0x80},      {"right", 0x20},
        {"cross", 0x4000},  {"circle", 0x2000},    {"square", 0x8000},  {"triangle", 0x1000},
        {"l1", 0x400},      {"r1", 0x800},         {"l2", 0x100},       {"r2", 0x200},
        {"l3", 0x2},        {"r3", 0x4},           {"options", 0x8},    {"touchpad", 0x100000},
        {"stickup", 0},     {"stickdown", 0},      {"stickleft", 0},    {"stickright", 0},
    }};
    static constexpr std::size_t kL2 = 10, kR2 = 11, kStickUp = 16;

    std::array<std::vector<std::uint8_t>, kActions.size()> keys;

    struct State {
        std::uint32_t buttons = 0;
        std::uint8_t l2 = 0, r2 = 0;
        int x = 0, y = 0; // left stick: -1, 0 or 1, down is positive
    };

    // Actions that aren't listed have no key. Unknown names are skipped; anything malformed is refused.
    static std::optional<HostKeys> Parse(std::string_view text) {
        HostKeys out;
        while (!text.empty()) {
            const auto end = text.find(';');
            const auto item = text.substr(0, end);
            text = end == text.npos ? std::string_view{} : text.substr(end + 1);
            const auto equals = item.find('=');
            if (equals == item.npos) return std::nullopt;
            std::vector<std::uint8_t> codes;
            for (auto list = item.substr(equals + 1); !list.empty();) {
                unsigned code = 0;
                const auto [next, error] = std::from_chars(list.data(), list.data() + list.size(), code);
                if (error != std::errc{} || code > 127) return std::nullopt;
                codes.push_back(static_cast<std::uint8_t>(code));
                list.remove_prefix(static_cast<std::size_t>(next - list.data()));
                if (list.empty()) break;
                if (list.front() != ',' || list.size() == 1) return std::nullopt;
                list.remove_prefix(1);
            }
            for (std::size_t i = 0; i < kActions.size(); ++i) {
                if (kActions[i].name == item.substr(0, equals)) out.keys[i] = std::move(codes);
            }
        }
        return out;
    }

    template <class Held> State Read(Held&& held) const {
        const auto pressed = [&](std::size_t action) {
            for (const auto code : keys[action]) {
                if (held(code)) return true;
            }
            return false;
        };
        State s;
        for (std::size_t i = 0; i < kStickUp; ++i) {
            if (pressed(i)) s.buttons |= kActions[i].button;
        }
        if (s.buttons & kActions[kL2].button) s.l2 = 255;
        if (s.buttons & kActions[kR2].button) s.r2 = 255;
        s.y = int(pressed(kStickUp + 1)) - int(pressed(kStickUp));
        s.x = int(pressed(kStickUp + 3)) - int(pressed(kStickUp + 2));
        return s;
    }
};

} // namespace armgt
