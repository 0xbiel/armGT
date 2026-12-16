#pragma once

#include <cstdint>

#if defined(__APPLE__) && defined(__aarch64__)
#include <cstdlib>
#include <mach/mach_time.h>
#endif

namespace armgt::aot {

// Track a single thread's uninterrupted stream of PAUSE instructions. A short
// wait between jobs at the same address should start with a fresh spin budget.
class PauseWindow {
public:
    bool should_wait(uint64_t pc, uint64_t now, uint64_t ticks_per_us) noexcept {
        if (site_ != pc || now - last_ > ticks_per_us) {
            site_ = pc;
            start_ = now;
            hints_ = 0;
        }
        last_ = now;
        if (++hints_ < 64 || now - start_ < 64 * ticks_per_us) return false;
        hints_ = 0;
        return true;
    }

    void resumed(uint64_t now) noexcept { last_ = now; }

private:
    uint64_t site_ = UINT64_MAX;
    uint64_t start_ = 0;
    uint64_t last_ = 0;
    unsigned hints_ = 0;
};

inline void GuestPause(uint64_t pc) noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
#if defined(__APPLE__) && defined(__aarch64__)
    // Only opt into timed backoff on a sustained idle loop. The guest never
    // promises a matching SEV, so a plain WFE could block indefinitely.
    static const uint64_t delay = []() -> uint64_t {
        const auto* env = std::getenv("ARMGT_PAUSE_BACKOFF_US");
        if (!env) return 0;
        char* end = nullptr;
        const auto us = std::strtoul(env, &end, 10);
        return *end == '\0' && us <= 32 ? us : 0;
    }();
    if (!delay) return;
    static const uint64_t ticks_per_us = []() -> uint64_t {
        mach_timebase_info_data_t info{};
        if (mach_timebase_info(&info) != 0 || !info.numer) return 0;
        return 1000ull * info.denom / info.numer;
    }();
    if (!ticks_per_us) return;
    static thread_local PauseWindow window;
    const auto now = mach_absolute_time();
    if (window.should_wait(pc, now, ticks_per_us)) {
        mach_wait_until(now + delay * ticks_per_us);
        window.resumed(mach_absolute_time());
    }
#else
    (void)pc;
#endif
}

} // namespace armgt::aot
