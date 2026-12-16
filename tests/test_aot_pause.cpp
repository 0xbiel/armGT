#include "aot_pause.hpp"
#include "test_check.hpp"

// One simulated tick is 1/24 us. A new task, even at the same PC,
// must not inherit the previous waiter's accumulated spin time.
int main() {
    using armgt::aot::PauseWindow;
    constexpr uint64_t ticks = 24;
    PauseWindow window;
    for (uint64_t t = 0; t < 64 * ticks; t += 8) {
        ARMGT_CHECK(!window.should_wait(12, t, ticks));
    }
    ARMGT_CHECK(window.should_wait(12, 64 * ticks, ticks));
    for (unsigned i = 1; i < 64; ++i) {
        ARMGT_CHECK(!window.should_wait(12, 64 * ticks + i, ticks));
    }
    ARMGT_CHECK(window.should_wait(12, 64 * ticks + 64, ticks));
    for (uint64_t t = 10000; t < 10000 + 64 * ticks; t += 4) {
        ARMGT_CHECK(!window.should_wait(12, t, ticks));
    }
    ARMGT_CHECK(!window.should_wait(16, 10000 + 64 * ticks, ticks));
    for (uint64_t t = 12000; t < 30000; ++t) {
        ARMGT_CHECK(!window.should_wait((t / 48) & 1, t, ticks));
    }
    for (uint64_t t = 31000; t < 100000; t += ticks + 1) {
        ARMGT_CHECK(!window.should_wait(0, t, ticks));
    }
    PauseWindow second_worker;
    ARMGT_CHECK(!second_worker.should_wait(12, 64 * ticks, ticks));
    return 0;
}
