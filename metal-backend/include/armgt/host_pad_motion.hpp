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

// Integrates body-frame angular velocity into the orientation scePadReadState reports.
// Identity is the controller lying flat, face up. The game turns on tilt correction
// (scePadSetTiltCorrectionState), so pitch and roll follow gravity: Align() snaps them to
// the measured gravity at connection and on scePadResetOrientation, and Update() pulls them
// back toward it (Mahony filter) so gyro drift can't leave "straight" tilted. Only yaw is
// relative to the last reset.
class PadOrientation {
public:
    void Reset() { q_ = {0, 0, 0, 1}; }

    // Shortest rotation that takes the measured "up" (the accelerometer's gravity reaction,
    // in the PS4 frame) to world up (+y). Falls back to identity without a usable reading.
    void Align(HostVec3 accel) {
        const float n = std::sqrt(accel.x * accel.x + accel.y * accel.y + accel.z * accel.z);
        if (!(n > 0.5f && n < 2.0f)) {
            Reset();
            return;
        }
        const HostVec3 u{accel.x / n, accel.y / n, accel.z / n};
        // u x (0,1,0) = (-u.z, 0, u.x); 1 + u.(0,1,0) = 1 + u.y
        const float w = 1.0f + u.y;
        if (w < 1e-4f) {
            q_ = {1, 0, 0, 0}; // upside down: half turn about x
            return;
        }
        const float m = std::sqrt(u.z * u.z + u.x * u.x + w * w);
        q_ = {-u.z / m, 0.0f, u.x / m, w / m};
    }

    // Gyro integration with a gravity correction. accel is in g; readings far from 1 g
    // (shaking, turning hard) are ignored for the correction.
    void Update(HostVec3 w, HostVec3 accel, float dt) {
        const float n = std::sqrt(accel.x * accel.x + accel.y * accel.y + accel.z * accel.z);
        if (n > 0.85f && n < 1.15f && std::isfinite(n)) {
            const HostVec3 a{accel.x / n, accel.y / n, accel.z / n};
            const auto [x, y, z, qw] = q_;
            // World up expressed in the body frame: R(q)^T * (0,1,0).
            const HostVec3 v{2 * (x * y + qw * z), 1 - 2 * (x * x + z * z), 2 * (y * z - qw * x)};
            const HostVec3 e{a.y * v.z - a.z * v.y, a.z * v.x - a.x * v.z, a.x * v.y - a.y * v.x};
            w = {w.x + kTiltGain * e.x, w.y + kTiltGain * e.y, w.z + kTiltGain * e.z};
        }
        Integrate(w, dt);
    }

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

    // rad/s of correction per unit of tilt error: about a 1 s time constant, slow enough
    // that steering stays gyro-driven, fast enough that drift never builds up.
    static constexpr float kTiltGain = 1.0f;

private:
    std::array<float, 4> q_{0, 0, 0, 1}; // x, y, z, w
};

// Learns the gyro's zero-rate offset while the controller rests (still, reading 1 g) and
// subtracts it, so a pad that isn't moving reports no rotation and yaw doesn't creep.
class GyroBias {
public:
    HostVec3 Correct(HostVec3 w, HostVec3 accel, float dt) {
        const HostVec3 c{w.x - bias_.x, w.y - bias_.y, w.z - bias_.z};
        const float rate = std::sqrt(c.x * c.x + c.y * c.y + c.z * c.z);
        const float g = std::sqrt(accel.x * accel.x + accel.y * accel.y + accel.z * accel.z);
        if (rate < kStillRate && std::fabs(g - 1.0f) < 0.06f && dt > 0) {
            still_ += dt;
            if (still_ >= kSettle) {
                const float k = std::min(1.0f, dt / kTimeConstant);
                bias_ = {Clamp(bias_.x + (w.x - bias_.x) * k), Clamp(bias_.y + (w.y - bias_.y) * k),
                         Clamp(bias_.z + (w.z - bias_.z) * k)};
            }
        } else {
            still_ = 0;
        }
        return {w.x - bias_.x, w.y - bias_.y, w.z - bias_.z};
    }

    HostVec3 Value() const { return bias_; }

private:
    static constexpr float kStillRate = 0.06f;    // rad/s, about 3.4 deg/s
    static constexpr float kSettle = 0.5f;        // s still before learning
    static constexpr float kTimeConstant = 2.0f;  // s
    static constexpr float kMaxBias = 0.15f;      // rad/s
    static float Clamp(float v) { return std::clamp(v, -kMaxBias, kMaxBias); }

    HostVec3 bias_{};
    float still_ = 0;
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
