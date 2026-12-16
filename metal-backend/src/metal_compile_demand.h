#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iterator>
#include <limits>

namespace armgt::metal {

// Single producer on the render thread. A count only affects scheduling,
// never eligibility, identity or the correctness of a compiled result.
struct RecentDraws {
    using Clock = std::chrono::steady_clock;
    static constexpr auto kWindow = std::chrono::milliseconds(250);
    std::atomic<Clock::time_point> latest{};
    std::atomic<unsigned> weight{0};
    Clock::time_point decay_at{}; // render thread only

    void Record(Clock::time_point now, unsigned n = 1) {
        unsigned value = weight.load(std::memory_order_relaxed);
        if (now >= decay_at) {
            if (now - decay_at >= kWindow / 2) value = 0;
            else value /= 2;
            decay_at = now + kWindow / 2;
        }
        weight.store(value + std::min(n, std::numeric_limits<unsigned>::max() - value),
                     std::memory_order_relaxed);
        latest.store(now, std::memory_order_relaxed);
    }
    unsigned Score(Clock::time_point now) const {
        const auto age = now - latest.load(std::memory_order_relaxed);
        if (age > kWindow) return 0;
        const auto value = weight.load(std::memory_order_relaxed);
        return age > kWindow / 2 ? value / 2 + value % 2 : value;
    }
};

// Hold the work queue mutex while choosing. An old request still gets a
// turn every four pops, even if a different car is on screen every frame.
template <class Queue>
auto PickLivePipeline(Queue& queue, unsigned& pops, RecentDraws::Clock::time_point now) {
    auto chosen = queue.begin();
    if (++pops % 4 && queue.size() > 1) {
        auto best = chosen->demand->Score(now);
        for (auto it = std::next(chosen); it != queue.end(); ++it) {
            const auto score = it->demand->Score(now);
            if (score > best) {
                chosen = it;
                best = score;
            }
        }
    }
    return chosen;
}

} // namespace armgt::metal
