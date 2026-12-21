#include "armgt/host_pad_motion.hpp"
#include "armgt/host_pad_slots.hpp"
#include "armgt/protocol.hpp"
#include "armgt/shm_ring.hpp"
#include "test_check.hpp"

#include <cmath>
#include <cstdio>
#include <memory>

namespace {

bool Near(float a, float b, float eps = 1e-3f) { return std::fabs(a - b) <= eps; }

void CheckSlots() {
    armgt::HostPadSlots<int> pads;
    const auto model = [](int id) -> std::string_view { return id == 1 ? "DS4" : "DualSense"; };
    pads.Update({1}, false, "DualSense", model);
    ARMGT_CHECK(!pads.players[0] && pads.players[1] == 1);
    pads.Update({1, 2}, false, "DualSense", model);
    ARMGT_CHECK(pads.players[0] == 2 && pads.players[1] == 1);
    pads.Update({1}, false, "", model);
    ARMGT_CHECK(!pads.players[0] && pads.players[1] == 1);
    pads.Update({1, 3}, false, "", model);
    ARMGT_CHECK(pads.players[0] == 3 && pads.players[1] == 1);
    pads.Update({}, false, "", model);
    pads.Update({2}, true, "", model);
    ARMGT_CHECK(!pads.players[0] && pads.players[1] == 2);
    pads.Update({2, 3}, true, "", model);
    pads.Update({3, 2}, true, "", model);
    ARMGT_CHECK(pads.players[0] == 3 && pads.players[1] == 2);
}

void CheckAxes() {
    using armgt::Ps4Acceleration;
    using armgt::Ps4AngularVelocity;
    // Poses measured on a DUALSHOCK 4 through GameController.
    const auto flat = Ps4Acceleration({-0.05f, 0.15f, -0.96f});
    ARMGT_CHECK(Near(flat.y, 0.96f) && Near(flat.x, 0.05f) && Near(flat.z, 0.15f));
    const auto light_bar_up = Ps4Acceleration({0.0f, -1.0f, 0.0f}); // controller points at the ceiling
    ARMGT_CHECK(Near(light_bar_up.z, -1.0f));                        // gravity reaction away from the player
    const auto right_grip_down = Ps4Acceleration({1.0f, 0.0f, 0.0f});
    ARMGT_CHECK(Near(right_grip_down.x, -1.0f));
    // Lifting the light bar spins about +x in both frames. Twisting flat (about the face
    // normal) is +z in GameController and +y on the PS4.
    ARMGT_CHECK(Near(Ps4AngularVelocity({2.0f, 0, 0}).x, 2.0f));
    ARMGT_CHECK(Near(Ps4AngularVelocity({0, 0, 1.5f}).y, 1.5f));
    ARMGT_CHECK(Near(Ps4AngularVelocity({0, 1.0f, 0}).z, -1.0f));
}

void CheckOrientation() {
    armgt::PadOrientation o;
    ARMGT_CHECK(o.Value()[3] == 1.0f);
    // A quarter turn about y in 1 ms steps.
    constexpr float kPi = 3.14159265f;
    for (int i = 0; i < 1000; ++i) o.Integrate({0, kPi / 2, 0}, 0.001f);
    const auto q = o.Value();
    ARMGT_CHECK(Near(q[0], 0) && Near(q[2], 0));
    ARMGT_CHECK(Near(q[1], std::sin(kPi / 4)) && Near(q[3], std::cos(kPi / 4)));
    // Turning back returns to identity, and a stall-sized dt or NaN changes nothing.
    for (int i = 0; i < 500; ++i) o.Integrate({0, -kPi, 0}, 0.001f);
    ARMGT_CHECK(Near(o.Value()[3], 1.0f) && Near(o.Value()[1], 0.0f));
    o.Integrate({NAN, 0, 0}, 0.004f);
    o.Integrate({1, 0, 0}, 0.0f);
    ARMGT_CHECK(Near(o.Value()[3], 1.0f));
    o.Integrate({3, 1, 2}, 0.2f);
    ARMGT_CHECK(!Near(o.Value()[3], 1.0f));
    o.Reset();
    ARMGT_CHECK(o.Value()[3] == 1.0f && o.Value()[0] == 0.0f);
}

// R(q) * v: body vector to world.
armgt::HostVec3 Rotate(const std::array<float, 4>& q, armgt::HostVec3 v) {
    const auto [x, y, z, w] = q;
    return {(1 - 2 * (y * y + z * z)) * v.x + 2 * (x * y - w * z) * v.y + 2 * (x * z + w * y) * v.z,
            2 * (x * y + w * z) * v.x + (1 - 2 * (x * x + z * z)) * v.y + 2 * (y * z - w * x) * v.z,
            2 * (x * z - w * y) * v.x + 2 * (y * z + w * x) * v.y + (1 - 2 * (x * x + y * y)) * v.z};
}

bool IsLevelUp(const std::array<float, 4>& q, armgt::HostVec3 accel, float eps) {
    const float n = std::sqrt(accel.x * accel.x + accel.y * accel.y + accel.z * accel.z);
    const auto up = Rotate(q, {accel.x / n, accel.y / n, accel.z / n});
    return Near(up.x, 0, eps) && Near(up.y, 1, eps) && Near(up.z, 0, eps);
}

void CheckTiltCorrection() {
    using armgt::HostVec3;
    // Held like a wheel: pitched 40 deg toward the player and rolled 25 deg to the right.
    const float p = 0.698f, r = 0.436f;
    const HostVec3 held{-std::sin(r) * std::cos(p), std::cos(r) * std::cos(p), std::sin(p)};
    armgt::PadOrientation o;
    o.Align(held);
    ARMGT_CHECK(IsLevelUp(o.Value(), held, 1e-4f));
    // Pure roll: the right side goes down, so body +x points below the horizon.
    o.Align({-std::sin(r), std::cos(r), 0});
    const auto right = Rotate(o.Value(), {1, 0, 0});
    ARMGT_CHECK(Near(right.y, -std::sin(r)) && Near(right.z, 0));
    o.Align({0, -1, 0}); // face down
    ARMGT_CHECK(IsLevelUp(o.Value(), {0, -1, 0}, 1e-4f));
    o.Align({0, 0, 0});
    ARMGT_CHECK(o.Value()[3] == 1.0f);

    // Started flat (the old identity) while actually held tilted, with a biased gyro: the
    // correction brings "up" back to gravity instead of keeping the start pose forever.
    o.Reset();
    for (int i = 0; i < 2500; ++i) o.Update({0.02f, -0.01f, 0.03f}, held, 0.004f); // 10 s
    ARMGT_CHECK(IsLevelUp(o.Value(), held, 0.05f));
    // Shaking (not 1 g) doesn't feed the correction.
    armgt::PadOrientation shaken;
    shaken.Update({0, 0, 0}, {0, 3.0f, 0}, 0.004f);
    ARMGT_CHECK(shaken.Value()[3] == 1.0f);
}

void CheckGyroBias() {
    armgt::GyroBias bias;
    const armgt::HostVec3 rest{0, 1, 0};
    const armgt::HostVec3 offset{0.02f, -0.015f, 0.01f};
    armgt::HostVec3 w{};
    for (int i = 0; i < 5000; ++i) w = bias.Correct(offset, rest, 0.004f); // 20 s at rest
    ARMGT_CHECK(Near(w.x, 0, 2e-3f) && Near(w.y, 0, 2e-3f) && Near(w.z, 0, 2e-3f));
    // A real turn isn't learned as bias and passes through (minus the learned offset).
    const auto turning = bias.Correct({1.5f, 0, 0}, rest, 0.004f);
    ARMGT_CHECK(Near(turning.x, 1.5f - 0.02f, 2e-3f));
    for (int i = 0; i < 250; ++i) bias.Correct({1.5f, 0, 0}, rest, 0.004f);
    ARMGT_CHECK(Near(bias.Value().x, 0.02f, 2e-3f));
}

void CheckTouch() {
    armgt::PadTouchTracker touch;
    ARMGT_CHECK(!touch.Update(0, 0, 0).active);
    const auto top_left = touch.Update(0, -1.0f, 1.0f);
    ARMGT_CHECK(top_left.active && top_left.x == 0 && top_left.y == 0);
    const auto first_id = top_left.id;
    const auto bottom_right = touch.Update(0, 1.0f, -1.0f);
    ARMGT_CHECK(bottom_right.x == 1919 && bottom_right.y == 949 && bottom_right.id == first_id);
    const auto second = touch.Update(1, 0.2f, 0.02f);
    ARMGT_CHECK(second.active && second.id != first_id && second.x == 1151 && second.y == 465);
    ARMGT_CHECK(!touch.Update(0, 0, 0).active);
    ARMGT_CHECK(touch.Update(0, 0.5f, 0.5f).id != first_id); // a new contact gets a new id
    ARMGT_CHECK(touch.Update(0, 4.0f, -4.0f).x == 1919);   // clamped
}

void CheckFeedbackWords() {
    using namespace armgt;
    const auto off = UnpackPadFeedback(0, 0, 0);
    ARMGT_CHECK(off == PadFeedback{});
    const auto on = UnpackPadFeedback(PackPadVibration(200, 17), PackPadLightBar(1, 2, 3), 5);
    ARMGT_CHECK(on.large_motor == 200 && on.small_motor == 17);
    ARMGT_CHECK(on.light_bar_set && on.light_bar == (std::array<std::uint8_t, 3>{1, 2, 3}));
    ARMGT_CHECK(on.orientation_resets == 5);
    // Black is a real colour, distinct from "use the controller default".
    ARMGT_CHECK(UnpackPadFeedback(0, PackPadLightBar(0, 0, 0), 0).light_bar_set);
}

void CheckSharedWords() {
    using namespace armgt;
    auto session = std::make_unique<SharedSessionLayout>();
    InitSharedSession(session.get(), 1u);
    ARMGT_CHECK(session->pad_vibration.load() == 0 && session->pad_light_bar.load() == 0);
    ReversePacket pkt{};
    pkt.opcode = ReverseOpcode::GuestPadMotion;
    pkt.payload.motion = NeutralPadMotion();
    pkt.payload.motion.touches[1] = {100, 200, 3, 1, {}};
    ARMGT_CHECK(ReverseRingTryPush(session.get(), pkt));
    ReversePacket out{};
    ARMGT_CHECK(ReverseRingTryPop(session.get(), out));
    ARMGT_CHECK(out.opcode == ReverseOpcode::GuestPadMotion && out.payload.motion == pkt.payload.motion);
}

} // namespace

int main() {
    CheckSlots();
    CheckAxes();
    CheckOrientation();
    CheckTiltCorrection();
    CheckGyroBias();
    CheckTouch();
    CheckFeedbackWords();
    CheckSharedWords();
    std::puts("host_pad_motion: ok");
    return 0;
}
