#pragma once
// Logitech wheels with a PlayStation mode, as a PS4 presents them. The wheel sends the PS4's own
// controller report (ID 1) with 12 more bytes for the steering wheel, the pedals and the shifter.
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>

namespace armgt::aot::wheel {

inline constexpr uint16_t kLogitech = 0x046d;
inline constexpr uint16_t kG29 = 0xc260, kG923 = 0xc267;
// The same wheels in their PC modes, which use another protocol.
inline constexpr uint16_t kG29Pc = 0xc24f, kG923Pc = 0xc266;

constexpr bool ps4_mode(uint16_t product) { return product == kG29 || product == kG923; }
constexpr bool pc_mode(uint16_t product) { return product == kG29Pc || product == kG923Pc; }
constexpr const char* name(uint16_t product) {
    return product == kG29 || product == kG29Pc ? "Logitech G29" : "Logitech G923";
}

// The size of a command in PC mode, padded with zeros. The G923 takes 16 bytes, tested. The G29 takes 7 on Linux,
// so use what it tells macOS (`reported`, or 0).
constexpr size_t pc_command_size(uint16_t product, int reported) {
    return product != kG29Pc ? 16 : reported >= 7 && reported <= 64 ? size_t(reported) : 7;
}

inline constexpr size_t kUniqueOffset = 43, kUniqueSize = 12;
using Unique = std::array<uint8_t, kUniqueSize>;

struct Input {
    uint32_t buttons = 0;  // ORBIS_PAD_BUTTON_*
    std::array<uint8_t, 4> sticks{128, 128, 128, 128};
    uint8_t l2 = 0, r2 = 0;
    Unique unique{};
};

// PS4 controller report 1, including its ID.
inline std::optional<Input> parse(std::span<const uint8_t> report) {
    if (report.size() < kUniqueOffset + kUniqueSize || report[0] != 1) return std::nullopt;
    Input in;
    std::memcpy(in.sticks.data(), &report[1], 4);
    // Hat positions run clockwise from up; 8 is released.
    static constexpr uint32_t up = 0x10, right = 0x20, down = 0x40, left = 0x80;
    static constexpr uint32_t hat[16] = {up, up | right, right, right | down, down, down | left, left, left | up};
    const uint8_t a = report[5], b = report[6], c = report[7];
    in.buttons = hat[a & 15];
    const auto map = [&](uint8_t byte, uint8_t bit, uint32_t button) { if (byte & bit) in.buttons |= button; };
    map(a, 0x10, 0x8000);  // square
    map(a, 0x20, 0x4000);  // cross
    map(a, 0x40, 0x2000);  // circle
    map(a, 0x80, 0x1000);  // triangle
    map(b, 0x01, 0x400);   // L1
    map(b, 0x02, 0x800);   // R1
    map(b, 0x04, 0x100);   // L2
    map(b, 0x08, 0x200);   // R2
    map(b, 0x20, 0x8);     // Options
    map(b, 0x40, 0x2);     // L3
    map(b, 0x80, 0x4);     // R3
    map(c, 0x02, 0x100000);
    in.l2 = report[8];
    in.r2 = report[9];
    std::memcpy(in.unique.data(), &report[kUniqueOffset], kUniqueSize);
    return in;
}

// The same wheels in PC mode: hat, 25 buttons, 16-bit steering and 8-bit pedals. This rebuilds the PS4 form.
inline std::optional<Input> parse_pc(std::span<const uint8_t> report) {
    if (report.size() < 9) return std::nullopt;
    const uint32_t bits = (report[0] | report[1] << 8 | report[2] << 16 | uint32_t(report[3]) << 24) >> 4;
    std::array<uint8_t, kUniqueOffset + kUniqueSize> ps4{1, 128, 128, 128, 128};
    const auto button = [&](int number) { return bits >> (number - 1) & 1; };
    ps4[5] = uint8_t((report[0] & 15) | button(2) << 4 | button(1) << 5 | button(3) << 6 | button(4) << 7);
    ps4[6] = uint8_t(button(6) | button(5) << 1 | button(8) << 2 | button(7) << 3 | button(9) << 4 | button(10) << 5 |
                     button(12) << 6 | button(11) << 7);
    ps4[8] = button(8) ? 255 : 0;
    ps4[9] = button(7) ? 255 : 0;
    uint8_t* u = &ps4[kUniqueOffset];
    u[0] = report[4];
    u[1] = report[5];
    for (int pedal = 0; pedal < 3; ++pedal) u[2 + 2 * pedal] = u[3 + 2 * pedal] = report[6 + pedal];
    u[8] = uint8_t((bits >> 12 & 0x3f) | button(19) << 7);  // gears 1-6, reverse
    // +, -, dial right, dial left, dial press, PS
    u[11] = uint8_t(button(20) << 4 | button(21) << 3 | button(22) << 2 | button(23) << 1 | button(24) << 5 | button(25));
    return parse(ps4);
}

// ScePadDeviceClassData for a steering wheel (device class 6).
struct WheelData {
    int32_t device_class = 6;
    uint8_t valid = 0;
    uint8_t pad[3]{};
    float angle = 0;
    uint16_t steering = 0x8000, accelerator = 0, brake = 0, clutch = 0, handbrake = 0;
    uint8_t gear = 0;
    uint8_t reserved = 0;
};
static_assert(sizeof(WheelData) == 24 && offsetof(WheelData, steering) == 12 && offsetof(WheelData, gear) == 22);

inline WheelData decode(const Unique& raw, int max_angle) {
    const auto word = [&](size_t at) { return uint16_t(raw[at] | raw[at + 1] << 8); };
    WheelData out;
    out.valid = 1;
    out.steering = word(0);
    out.angle = (float(out.steering) - 32768.f) / 65536.f * float(max_angle);
    // The pedals read 0xffff when released.
    out.accelerator = uint16_t(~word(2));
    out.brake = uint16_t(~word(4));
    out.clutch = uint16_t(~word(6));
    out.gear = raw[8];
    return out;
}

struct State {
    bool connected = false;
    uint8_t connections = 0;  // Counts up, so the game notices a reconnected wheel.
    uint16_t vendor = 0, product = 0;
    Input input;
};

// Host side (aot_service_wheel.cpp).
State state();
bool wait_connected(int milliseconds);
int max_angle();
uint8_t capability();
int32_t output_report(uint8_t id, const uint8_t* data, size_t size);
int32_t feature_report(uint8_t id, uint8_t* data, size_t size, bool set);
bool handle_usb_events(std::chrono::microseconds timeout);

}  // namespace armgt::aot::wheel
