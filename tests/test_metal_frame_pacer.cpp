#include "metal_frame_pacer.h"
#include "test_check.hpp"

#include <cstdio>
#include <deque>
#include <random>

using armgt::FramePacer;

namespace {

struct Result {
    double uneven = 0;      // Share of frames whose time on screen is over 3 ms from the time they moved.
    double held = 0;        // Mean time a finished frame waits for its turn.
    double uneven_now = 0;  // The same share when frames are shown as soon as they are ready.
};

// GT7 starts a frame at a tick and it is ready `work` later. `drift` is the error of the tick clock.
Result Race(double work, double jitter, double spike_share, double drift = 0, std::uint32_t first_tick = 1000) {
    FramePacer pacer;
    std::mt19937 random(7);
    std::normal_distribution<double> noise(0.0, jitter);
    std::uniform_real_distribution<double> chance(0.0, 1.0);
    double shown = 0, shown_now = 0;
    std::uint32_t tick = first_tick, last = tick;
    Result r;
    int uneven = 0, uneven_now = 0, count = 0;
    for (int i = 0; i < 4000; ++i) {
        const double frame = std::max(0.012, work + noise(random) + (chance(random) < spike_share ? 0.06 : 0.0));
        const double ready = 5.03 + (tick - first_tick) * FramePacer::kTick * (1 + drift) + frame;
        const double at = pacer.Schedule(tick, ready - 0.004);
        pacer.Ready(tick, ready);
        const double next = std::max(ready, at);
        if (i > 200) {
            const double step = (tick - last) * FramePacer::kTick;
            uneven += std::abs(next - shown - step) > 0.003;
            uneven_now += std::abs(ready - shown_now - step) > 0.003;
            r.held += next - ready;
            ++count;
        }
        shown = next;
        shown_now = ready;
        last = tick;
        // The next frame starts at the first tick after this one's CPU work.
        tick += static_cast<std::uint32_t>(std::max(1.0, std::ceil(frame / FramePacer::kTick - 0.2)));
    }
    r.uneven = double(uneven) / count;
    r.uneven_now = double(uneven_now) / count;
    r.held /= count;
    return r;
}

void Check(const char* name, const Result& r, double limit) {
    std::printf("%-8s uneven %.1f%% (was %.1f%%), held %.1f ms\n", name, r.uneven * 100, r.uneven_now * 100,
                r.held * 1000);
    ARMGT_CHECK(r.uneven < limit);
    ARMGT_CHECK(r.uneven_now > 0.4);
    ARMGT_CHECK(r.held < 0.012);
}

} // namespace

int main() {
    Check("race", Race(0.022, 0.004, 0.0), 0.12);
    Check("spikes", Race(0.022, 0.004, 0.02), 0.16);
    Check("slow", Race(0.045, 0.006, 0.0), 0.16);
    // The short hold leaves less room for a clock that is 0.1% off, far more than a real one.
    Check("drift", Race(0.022, 0.004, 0.0, 0.001), 0.25);
    Check("wrap", Race(0.022, 0.004, 0.0, 0, 0xfffffe00u), 0.12);

    // No tick, a tick that goes back and a long pause all show frames at once.
    FramePacer pacer;
    const auto feed = [&](std::uint32_t from, double time) {
        double at = 0;
        for (std::uint32_t i = 0; i < 60; ++i) {
            const double t = time + i * FramePacer::kTick;
            at = pacer.Schedule(from + i, t);
            pacer.Ready(from + i, t + (i % 4 ? 0.01 : 0.02));
        }
        return at;
    };
    ARMGT_CHECK(feed(100, 1.0) > 0);
    ARMGT_CHECK(pacer.Schedule(0, 3.0) == 0);
    ARMGT_CHECK(feed(200, 4.0) > 0);
    ARMGT_CHECK(pacer.Schedule(150, 6.0) == 0);
    ARMGT_CHECK(feed(300, 7.0) > 0);
    ARMGT_CHECK(pacer.Schedule(2000, 40.0) == 0);
    ARMGT_CHECK(feed(2001, 40.0 + FramePacer::kTick) > 0);
    ARMGT_CHECK(pacer.Delay() > 0.01 && pacer.Delay() < 0.03);
    // A clock that jumps back must not hold a frame until it catches up.
    ARMGT_CHECK(pacer.Schedule(2061, 30.0) == 0);
    return 0;
}
