#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace armgt {

// Decides when each game frame goes on screen. GT7 moves the world in whole 1/60 s ticks and
// tells us which tick a frame shows. Showing every frame as soon as it is ready makes motion
// uneven: a frame that moved 17 ms can stay for 37 ms. Frames are shown a steady delay after
// their tick instead, so the time between two frames equals the time that passed in the game.
class FramePacer {
public:
    static constexpr double kTick = 1.0 / 60.0;

    // Times are host seconds. Returns when to show this frame, or 0 to show it once it is ready.
    double Schedule(std::uint32_t tick, double now) {
        std::scoped_lock lock(mutex_);
        const auto step = static_cast<std::int32_t>(tick - last_tick_);
        // Start again without a tick, and after a menu change, a stall or a new session.
        if (!tick || !last_tick_ || step < 0 || step > kMaxStep) {
            last_target_ = delay_ = 0;
            count_ = shorter_ = 0;
            origin_ = now;
            origin_tick_ = last_tick_ = tick;
            return 0;
        }
        last_tick_ = tick;
        if (count_ < kWarmup) return 0;
        MoveDelay();
        // Follow the previous frame by exactly the game's step, and correct the plan bit by bit.
        const double ideal = GameTime(tick) + delay_;
        const double next = last_target_ + step * kTick;
        const bool jump = !last_target_ || std::abs(ideal - next) > kMaxDrift;
        last_target_ = jump ? ideal : next + std::clamp(ideal - next, -kNudge, kNudge);
        return last_target_ > now && last_target_ < now + kMaxWait ? last_target_ : 0;
    }

    // The GPU finished the frame at this time.
    void Ready(std::uint32_t tick, double time) {
        std::scoped_lock lock(mutex_);
        if (!last_tick_ || !(time > 0) || tick - origin_tick_ > last_tick_ - origin_tick_) return;
        delays_[count_++ % delays_.size()] = time - GameTime(tick);
    }

    double Delay() const {
        std::scoped_lock lock(mutex_);
        return delay_;
    }

private:
    static constexpr std::int32_t kMaxStep = 30;
    static constexpr std::size_t kWarmup = 20;
    static constexpr double kMargin = 0.001;
    static constexpr double kNudge = 0.0004;
    static constexpr double kMaxExtra = 0.008;  // Never hold a typical frame for longer than this.
    static constexpr double kMaxDrift = 0.025;
    static constexpr double kMaxWait = 0.1;

    double GameTime(std::uint32_t tick) const {
        return origin_ + static_cast<std::int32_t>(tick - origin_tick_) * kTick;
    }

    // Long enough for three of four recent frames. Waiting for nine of ten was hardly smoother in a race,
    // but it held frames back for 14 ms. Grow at once, but only shrink after the delay
    // has been too long for a while, so one quick stretch doesn't make the next frames late.
    void MoveDelay() {
        auto recent = delays_;
        const auto size = std::min(count_, recent.size());
        const auto at = [&](std::size_t percent) {
            const auto it = recent.begin() + static_cast<std::ptrdiff_t>((size - 1) * percent / 100);
            std::nth_element(recent.begin(), it, recent.begin() + static_cast<std::ptrdiff_t>(size));
            return *it;
        };
        const double wanted = std::min(at(75) + kMargin, at(50) + kMaxExtra);
        if (!last_target_ || wanted > delay_ + kSmall) {
            delay_ = wanted;
            shorter_ = 0;
        } else if (wanted >= delay_ - 2 * kSmall) {
            shorter_ = 0;
        } else if (++shorter_ >= delays_.size()) {
            delay_ = wanted;
            shorter_ = 0;
        }
    }
    static constexpr double kSmall = 0.002;

    mutable std::mutex mutex_;
    std::array<double, 90> delays_{};
    std::size_t count_ = 0;
    std::size_t shorter_ = 0;
    std::uint32_t last_tick_ = 0;
    std::uint32_t origin_tick_ = 0;
    double origin_ = 0;
    double delay_ = 0;
    double last_target_ = 0;
};

} // namespace armgt
