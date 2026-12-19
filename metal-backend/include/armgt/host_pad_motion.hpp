#pragma once

#include "armgt/protocol.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace armgt {

struct HostVec3 {
    float x = 0, y = 0, z = 0;
};

// GameController reports DualShock 4 and DualSense motion in the CoreMotion frame: x right,
// y toward the light bar, z out of the face, with acceleration along gravity (flat reads -1 g
// on z). The PS4 frame has y out of the face and z toward the player, and reports the
// reaction to gravity (flat reads +1 g on y). Both use g and rad/s.
constexpr HostVec3 Ps4Acceleration(HostVec3 a) { return {-a.x, -a.z, a.y}; }
constexpr HostVec3 Ps4AngularVelocity(HostVec3 w) { return {w.x, w.z, -w.y}; }

// Integrates body-frame angular velocity into the orientation scePadReadState reports. It
// starts at identity and returns there on scePadResetOrientation, as in shadPS4.
class PadOrientation {
public:
    void Reset() { q_ = {0, 0, 0, 1}; }

    void Integrate(HostVec3 w, float dt) {
        const float rate = std::sqrt(w.x * w.x + w.y * w.y + w.z * w.z);
        const float angle = rate * dt;
        if (!(angle > 1e-7f) || !std::isfinite(angle)) return;
        const float s = std::sin(angle * 0.5f) / rate;
        const std::array<float, 4> d{w.x * s, w.y * s, w.z * s, std::cos(angle * 0.5f)};
        const auto [x, y, z, qw] = q_;
        q_ = {qw * d[0] + x * d[3] + y * d[2] - z * d[1],
              qw * d[1] + y * d[3] + z * d[0] - x * d[2],
              qw * d[2] + z * d[3] + x * d[1] - y * d[0],
              qw * d[3] - x * d[0] - y * d[1] - z * d[2]};
        const float n = std::sqrt(q_[0] * q_[0] + q_[1] * q_[1] + q_[2] * q_[2] + q_[3] * q_[3]);
        if (n > 0) for (auto& c : q_) c /= n;
    }

    const std::array<float, 4>& Value() const { return q_; }

private:
    std::array<float, 4> q_{0, 0, 0, 1}; // x, y, z, w
};

// Maps GameController touchpad positions (-1..1, +y at the top, exactly 0,0 with no finger)
// to DS4 touchpad pixels, and gives each new contact a fresh id like the PS4 does.
class PadTouchTracker {
public:
    static constexpr std::uint16_t kWidth = 1920;
    static constexpr std::uint16_t kHeight = 950;

    PadTouchPoint Update(std::size_t slot, float x, float y) {
        auto& t = touches_[slot];
        if (x == 0.0f && y == 0.0f) {
            t = {};
            return t;
        }
        if (!t.active) {
            t.active = 1;
            t.id = next_id_;
            next_id_ = static_cast<std::uint8_t>((next_id_ + 1) & 0x7F);
        }
        t.x = Scale(x, kWidth);
        t.y = Scale(-y, kHeight);
        return t;
    }

private:
    static std::uint16_t Scale(float v, std::uint16_t size) {
        const float unit = std::clamp((v + 1.0f) * 0.5f, 0.0f, 1.0f);
        return static_cast<std::uint16_t>(std::lround(unit * float(size - 1)));
    }

    std::array<PadTouchPoint, 2> touches_{};
    std::uint8_t next_id_ = 0;
};

// What the game sees with no controller motion: level, at rest, nothing touched.
constexpr PadMotion NeutralPadMotion() {
    PadMotion m{};
    m.orientation = {0, 0, 0, 1};
    m.acceleration = {0, 1, 0};
    return m;
}

} // namespace armgt
