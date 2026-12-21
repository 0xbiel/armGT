#include "metal_host_pad.h"

#include "armgt/host_pad_motion.hpp"
#include "armgt/host_pad_slots.hpp"

#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// One rumble motor on the rumble queue. GameController haptic engines reject CoreHaptics'
// advanced (looping) players with error 4097, so each level plays as a plain player holding a
// continuous event of that intensity, replaced when the level changes or the event nears its end.
@interface ArmGtPadMotor : NSObject
@property(nonatomic, strong) CHHapticEngine* engine;
@property(nonatomic, strong) id<CHHapticPatternPlayer> player;
@property(nonatomic) float sharpness;
@property(nonatomic) float level;
@property(nonatomic) CFAbsoluteTime started;
@end
@implementation ArmGtPadMotor
@end

namespace armgt {
namespace {

bool PadTrace() {
    static const bool on = [] {
        const char* v = std::getenv("ARMGT_PAD_TRACE");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

// Use the same extended-gamepad order as ReadHostPad. Keep the game in
// control of the light in solo play and restore every light on detach.
struct PlayerLights {
    GCController* pads[4]{};
    GCColor* original[4]{};
    unsigned count = 0;

    void Restore() {
        for (unsigned i = 0; i < count; ++i) {
            if (original[i]) pads[i].light.color = original[i];
            original[i] = nil;
            pads[i] = nil;
        }
        count = 0;
    }

    bool Update(const std::array<GCController*, 4>& next, unsigned size) {
        if (size < 2) size = 0;
        if (size == count && std::equal(next.begin(), next.begin() + size, pads)) return false;
        Restore();
        constexpr float colors[][3] = {{0, .28f, 1}, {1, .05f, .08f}, {0, 1, .27f}, {1, .13f, .66f}};
        count = size;
        for (unsigned i = 0; i < count; ++i) {
            pads[i] = next[i];
            if (!pads[i].light) continue;
            original[i] = pads[i].light.color;
            pads[i].light.color = [[GCColor alloc] initWithRed:colors[i][0] green:colors[i][1] blue:colors[i][2]];
        }
        return true;
    }
};

constexpr double kEventSeconds = 30.0; // CoreHaptics' longest continuous event
constexpr double kReplaceAfter = 25.0;

void StopMotor(ArmGtPadMotor* m) {
    if (m.player) [m.player stopAtTime:CHHapticTimeImmediate error:nil];
    m.player = nil;
    m.level = 0;
}

void DropMotor(ArmGtPadMotor* m) {
    StopMotor(m);
    if (m.engine) [m.engine stopWithCompletionHandler:nil];
    m.engine = nil;
}

bool StartEngine(ArmGtPadMotor* m, GCController* controller, GCHapticsLocality locality, dispatch_queue_t queue) {
    if (m.engine) return true;
    CHHapticEngine* engine = [controller.haptics createEngineWithLocality:locality];
    if (!engine) return false;
    engine.playsHapticsOnly = YES;
    __weak ArmGtPadMotor* weak = m;
    __weak CHHapticEngine* weak_engine = engine;
    // The system stops or resets engines (sleep, reconnect). Rebuild on the next request.
    void (^forget)(void) = ^{
        dispatch_async(queue, ^{
            ArmGtPadMotor* motor = weak;
            if (motor && motor.engine == weak_engine) {
                motor.player = nil;
                motor.engine = nil;
                motor.level = 0;
            }
        });
    };
    engine.stoppedHandler = ^(CHHapticEngineStoppedReason) { forget(); };
    engine.resetHandler = forget;
    NSError* error = nil;
    if (![engine startAndReturnError:&error]) {
        std::fprintf(stderr, "[armgt-input] Rumble unavailable: %s\n", error.localizedDescription.UTF8String ?: "unknown");
        return false;
    }
    m.engine = engine;
    return true;
}

void SetMotor(ArmGtPadMotor* m, GCController* controller, GCHapticsLocality locality, float level,
              dispatch_queue_t queue) {
    if (level <= 0.0f) {
        StopMotor(m);
        return;
    }
    const CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    if (m.player && m.level == level && now - m.started < kReplaceAfter) return;
    if (!controller.haptics || !StartEngine(m, controller, locality, queue)) return;
    NSArray* params = @[
        [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticIntensity value:level],
        [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticSharpness value:m.sharpness],
    ];
    CHHapticEvent* event = [[CHHapticEvent alloc] initWithEventType:CHHapticEventTypeHapticContinuous
                                                         parameters:params
                                                       relativeTime:0
                                                           duration:kEventSeconds];
    NSError* error = nil;
    CHHapticPattern* pattern = [[CHHapticPattern alloc] initWithEvents:@[event] parameters:@[] error:&error];
    id<CHHapticPatternPlayer> player = pattern ? [m.engine createPlayerWithPattern:pattern error:&error] : nil;
    if (!player || ![player startAtTime:CHHapticTimeImmediate error:&error]) {
        static int failures = 0;
        if (failures++ < 3) {
            std::fprintf(stderr, "[armgt-input] Rumble failed: %s\n", error.localizedDescription.UTF8String ?: "unknown");
        }
        DropMotor(m);
        return;
    }
    // Start the new level before stopping the old one so steady rumble has no gap.
    if (m.player) [m.player stopAtTime:CHHapticTimeImmediate error:nil];
    m.player = player;
    m.level = level;
    m.started = now;
}

} // namespace

struct HostPad::State {
    GCController* controller = nil;
    GCColor* original_light = nil;
    PlayerLights lights;
    HostPadSlots<GCController*> slots;
    const std::string input = std::getenv("ARMGT_P2_INPUT") ?: "";
    const std::string primary = std::getenv("ARMGT_P1_MODEL") ?: "";

    std::array<GCController*, 4> Controllers() {
        std::array<GCController*, 4> pads{};
        unsigned count = 0;
        for (GCController* pad in [GCController controllers]) {
            if (pad.extendedGamepad) pads[count++] = pad;
            if (count == pads.size()) break;
        }
        if (input != "controller" && input != "swapped") return pads;
        slots.Update(pads, input == "swapped", primary, [](GCController* pad) {
            return std::string_view{pad.productCategory.UTF8String ?: ""};
        });
        return slots.players;
    }
    dispatch_queue_t rumble_queue = dispatch_queue_create("org.armgt.rumble", DISPATCH_QUEUE_SERIAL);
    ArmGtPadMotor* large = [ArmGtPadMotor new];
    ArmGtPadMotor* small = [ArmGtPadMotor new];
    // Latest requested levels; one queued update applies whatever is newest.
    struct RumbleRequest {
        std::atomic<std::uint32_t> levels{0};
        std::atomic<bool> queued{false};
    };
    std::shared_ptr<RumbleRequest> rumble = std::make_shared<RumbleRequest>();
    bool split_motors = false;

    PadOrientation orientation;
    GyroBias gyro_bias;
    bool align_orientation = true; // snap tilt to gravity on the first motion sample
    PadTouchTracker touch;
    std::uint32_t orientation_resets = 0;
    std::chrono::steady_clock::time_point last_poll{};

    std::optional<PadFeedback> applied;
    bool logged_rumble = false, logged_light = false;
    std::uint32_t logged_resets = 0;
    std::chrono::steady_clock::time_point next_rumble_refresh{};
    std::chrono::steady_clock::time_point next_trace{};

    void Attach(GCController* c) {
        ReleaseController();
        controller = c;
        orientation.Reset();
        gyro_bias = {};
        align_orientation = true;
        touch = {};
        applied.reset();
        if (!c) return;
        if (GCMotion* m = c.motion; m && m.sensorsRequireManualActivation && !m.sensorsActive) m.sensorsActive = YES;
        original_light = c.light.color;
        NSSet<GCHapticsLocality>* places = c.haptics.supportedLocalities;
        split_motors = [places containsObject:GCHapticsLocalityLeftHandle] &&
                       [places containsObject:GCHapticsLocalityRightHandle];
        std::fprintf(stderr, "[armgt-input] Controller features: motion=%d touchpad=%d rumble=%s light=%d\n",
                     c.motion && c.motion.hasRotationRate ? 1 : 0,
                     [c.extendedGamepad isKindOfClass:[GCDualShockGamepad class]] ||
                             [c.extendedGamepad isKindOfClass:[GCDualSenseGamepad class]]
                         ? 1
                         : 0,
                     !c.haptics ? "none" : split_motors ? "left+right" : "single", c.light ? 1 : 0);
    }

    void ReleaseController() {
        ArmGtPadMotor* l = large;
        ArmGtPadMotor* s = small;
        dispatch_sync(rumble_queue, ^{
            DropMotor(l);
            DropMotor(s);
        });
        if (controller && controller.light && original_light) controller.light.color = original_light;
        if (controller && controller.motion && controller.motion.sensorsRequireManualActivation) {
            controller.motion.sensorsActive = NO;
        }
        controller = nil;
        original_light = nil;
    }
};

HostPad::HostPad() : state_(std::make_unique<State>()) {
    state_->large.sharpness = 0.2f; // low-frequency weight
    state_->small.sharpness = 0.8f;
}

HostPad::~HostPad() {
    @autoreleasepool {
        state_->lights.Restore();
        state_->ReleaseController();
    }
}

GCController* HostPad::Controller(unsigned slot) {
    if (slot >= 4 || (slot == 1 && state_->input == "keyboard")) return nil;
    return state_->Controllers()[slot];
}

PadMotion HostPad::Poll(std::uint32_t orientation_resets) {
    @autoreleasepool {
        auto& s = *state_;
        const auto pads = s.Controllers();
        unsigned count = pads.size();
        while (count && !pads[count - 1]) --count;
        GCController* c = pads[0];
        if (c != s.controller) {
            s.lights.Restore();
            s.Attach(c);
        }
        if (s.lights.Update(pads, count)) s.applied.reset();
        const auto now = std::chrono::steady_clock::now();
        const float dt = s.last_poll == decltype(now){}
                             ? 0.0f
                             : std::min(std::chrono::duration<float>(now - s.last_poll).count(), 0.05f);
        s.last_poll = now;
        if (orientation_resets != s.orientation_resets) {
            if (s.logged_resets++ < 3) std::fprintf(stderr, "[armgt-input] Game reset controller orientation\n");
            s.orientation_resets = orientation_resets;
            s.align_orientation = true;
        }
        if (!c) return NeutralPadMotion();

        PadMotion out = NeutralPadMotion();
        GCMotion* motion = c.motion;
        if (motion && motion.hasRotationRate) {
            const GCRotationRate r = motion.rotationRate;
            const GCAcceleration a = motion.acceleration;
            const HostVec3 g = Ps4Acceleration({float(a.x), float(a.y), float(a.z)});
            const HostVec3 w =
                s.gyro_bias.Correct(Ps4AngularVelocity({float(r.x), float(r.y), float(r.z)}), g, dt);
            if (s.align_orientation && (g.x != 0 || g.y != 0 || g.z != 0)) {
                s.orientation.Align(g);
                s.align_orientation = false;
            } else {
                s.orientation.Update(w, g, dt);
            }
            out.orientation = s.orientation.Value();
            out.acceleration = {g.x, g.y, g.z};
            out.angular_velocity = {w.x, w.y, w.z};
        }
        GCControllerDirectionPad* touches[2] = {nil, nil};
        if (auto* ds4 = [c.extendedGamepad isKindOfClass:[GCDualShockGamepad class]]
                            ? static_cast<GCDualShockGamepad*>(c.extendedGamepad)
                            : nil) {
            touches[0] = ds4.touchpadPrimary;
            touches[1] = ds4.touchpadSecondary;
        } else if (auto* ds5 = [c.extendedGamepad isKindOfClass:[GCDualSenseGamepad class]]
                                   ? static_cast<GCDualSenseGamepad*>(c.extendedGamepad)
                                   : nil) {
            touches[0] = ds5.touchpadPrimary;
            touches[1] = ds5.touchpadSecondary;
        }
        for (std::size_t i = 0; i < 2; ++i) {
            if (touches[i]) out.touches[i] = s.touch.Update(i, touches[i].xAxis.value, touches[i].yAxis.value);
        }

        if (PadTrace() && now >= s.next_trace) {
            s.next_trace = now + std::chrono::seconds(1);
            std::fprintf(stderr,
                         "[armgt-input] motion q=(%.2f %.2f %.2f %.2f) accel=(%.2f %.2f %.2f) gyro=(%.2f %.2f %.2f) "
                         "bias=(%.3f %.3f %.3f) touch=%u:%u,%u %u:%u,%u\n",
                         out.orientation[0], out.orientation[1], out.orientation[2], out.orientation[3],
                         out.acceleration[0], out.acceleration[1], out.acceleration[2], out.angular_velocity[0],
                         out.angular_velocity[1], out.angular_velocity[2], s.gyro_bias.Value().x,
                         s.gyro_bias.Value().y, s.gyro_bias.Value().z, out.touches[0].active, out.touches[0].x,
                         out.touches[0].y, out.touches[1].active, out.touches[1].x, out.touches[1].y);
        }
        return out;
    }
}

void HostPad::Apply(const PadFeedback& feedback) {
    @autoreleasepool {
        auto& s = *state_;
        GCController* c = s.controller;
        if (!c) return;
        // Re-send held rumble now and then so a motor the system stopped starts again.
        const auto now = std::chrono::steady_clock::now();
        const bool refresh = (feedback.large_motor || feedback.small_motor) && now >= s.next_rumble_refresh;
        if (s.applied && *s.applied == feedback && !refresh) return;
        if (refresh) s.next_rumble_refresh = now + std::chrono::seconds(1);
        const bool light_changed = !s.applied || s.applied->light_bar_set != feedback.light_bar_set ||
                                   s.applied->light_bar != feedback.light_bar;
        const bool rumble_changed = refresh || !s.applied || s.applied->large_motor != feedback.large_motor ||
                                    s.applied->small_motor != feedback.small_motor;
        s.applied = feedback;
        if (!s.logged_light && feedback.light_bar_set) {
            s.logged_light = true;
            std::fprintf(stderr, "[armgt-input] Game set light bar %u,%u,%u\n", feedback.light_bar[0],
                         feedback.light_bar[1], feedback.light_bar[2]);
        }
        if (!s.logged_rumble && (feedback.large_motor || feedback.small_motor)) {
            s.logged_rumble = true;
            std::fprintf(stderr, "[armgt-input] Game started rumble (large=%u small=%u)\n", feedback.large_motor,
                         feedback.small_motor);
        }

        if (light_changed && !s.lights.count && c.light) {
            if (feedback.light_bar_set) {
                c.light.color = [[GCColor alloc] initWithRed:feedback.light_bar[0] / 255.0f
                                                       green:feedback.light_bar[1] / 255.0f
                                                        blue:feedback.light_bar[2] / 255.0f];
            } else if (s.original_light) {
                c.light.color = s.original_light;
            }
        }
        if (rumble_changed && c.haptics) {
            if (PadTrace()) {
                std::fprintf(stderr, "[armgt-input] rumble large=%u small=%u\n", feedback.large_motor,
                             feedback.small_motor);
            }
            auto request = s.rumble;
            request->levels.store(PackPadVibration(feedback.large_motor, feedback.small_motor));
            if (!request->queued.exchange(true)) {
                ArmGtPadMotor* lm = s.large;
                ArmGtPadMotor* sm = s.small;
                const bool split = s.split_motors;
                dispatch_queue_t queue = s.rumble_queue;
                dispatch_async(queue, ^{
                    request->queued.store(false);
                    const auto levels = UnpackPadFeedback(request->levels.load(), 0, 0);
                    const float large = levels.large_motor / 255.0f;
                    const float small = levels.small_motor / 255.0f;
                    if (split) {
                        SetMotor(lm, c, GCHapticsLocalityLeftHandle, large, queue);
                        SetMotor(sm, c, GCHapticsLocalityRightHandle, small, queue);
                    } else {
                        SetMotor(lm, c, GCHapticsLocalityDefault, std::max(large, small), queue);
                    }
                });
            }
        }
    }
}

} // namespace armgt
