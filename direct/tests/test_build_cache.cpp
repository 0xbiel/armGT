#include "armgt/direct/build_cache.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <latch>
#include <stdexcept>
#include <thread>

namespace {
using Cache = armgt::direct::BuildCache<int, int>;
using namespace std::chrono_literals;

void Concurrent(bool success, Cache::Policy policy = Cache::Policy::Reject) {
    Cache cache{2, 10, policy};
    std::array<Cache::Result, 12> results{};
    std::array<std::thread, 12> threads;
    std::latch started{1}, finish{1};
    std::atomic_uint calls{};
    const auto run = [&](unsigned n) {
        results[n] = cache.Get(1, 6, [&]() -> Cache::Result {
            ++calls;
            started.count_down();
            finish.wait();
            if (!success) throw std::runtime_error("compiler error");
            return std::make_shared<const int>(123);
        });
    };
    threads[0] = std::thread(run, 0);
    started.wait();
    for (unsigned i = 1; i < threads.size(); ++i) threads[i] = std::thread(run, i);
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (cache.Snapshot().joins < threads.size() - 1) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    // A different key can progress while the first one is still compiling.
    const auto fresh = [] { return std::make_shared<const int>(456); };
    assert(!cache.Get(2, 5, fresh));
    auto second = cache.Get(2, 4, fresh);
    assert(second && *second == 456);
    if (policy == Cache::Policy::Reject) second.reset();
    assert(cache.Contains(1) && !cache.HasRoom(1));
    assert(!cache.CanAdmit(1));
    assert(!cache.Get(3, 1, fresh));
    finish.count_down();
    for (auto& thread : threads) thread.join();
    assert(calls == 1);
    for (const auto& result : results) {
        assert(result == results.front());
        assert(bool(result) == success);
        if (result) assert(*result == 123);
    }
    const auto stats = cache.Snapshot();
    assert(stats.builds == 2 && stats.rejected == 2 && stats.joins == threads.size() - 1);
    assert(stats.failed == unsigned(!success) && stats.ready == 1u + unsigned(success));
    assert(stats.bytes == (success ? 10u : 4u));
    // Failed builds can retry. Ready hits work even when capacity is full.
    assert(*cache.Get(1, 6, fresh) == (success ? 123 : 456));
    assert(cache.Snapshot().hits == unsigned(success));
    assert(cache.Snapshot().bytes == 10);
}

void RecycleIdle() {
    auto fresh = [] { return std::make_shared<const int>(123); };
    Cache cache{3, 12, Cache::Policy::RecycleIdle};
    Cache::Lookup status{};
    auto pinned = cache.Get(1, 5, fresh, &status);
    assert(pinned && status == Cache::Lookup::Build);
    assert(cache.Get(2, 3, fresh));
    assert(cache.Get(3, 2, fresh));
    assert(cache.Get(2, 3, fresh, &status) && status == Cache::Lookup::Hit);
    assert(!cache.HasRoom(1) && cache.CanAdmit(7));
    assert(!cache.CanAdmit(0) && !cache.CanAdmit(8) && !cache.CanAdmit(std::size_t(-1)));
    assert(cache.Snapshot().evicted == 0 && cache.Snapshot().builds == 3);
    assert(!cache.Get(4, 8, fresh, &status) && status == Cache::Lookup::Capacity);
    assert(!cache.Get(4, 0, fresh));
    assert(!cache.Get(4, std::size_t(-1), fresh));
    assert(cache.Snapshot().evicted == 0);
    // The oldest entry is in use, the second was just touched.
    assert(cache.Get(4, 1, fresh));
    assert(cache.Contains(1) && cache.Contains(2) && !cache.Contains(3) && cache.Contains(4));
    assert(cache.Snapshot().evicted == 1 && cache.Snapshot().bytes == 9);
    // Two removals are necessary to satisfy this reservation.
    assert(cache.Get(5, 7, fresh));
    const auto stats = cache.Snapshot();
    assert(stats.evicted == 3 && stats.ready == 2 && stats.bytes == 12 && stats.rejected == 3);
    assert(!cache.Get(6, 12, fresh) && cache.Contains(5));
    pinned.reset();
    assert(!cache.Get(6, 12, [] { return Cache::Result{}; }));
    assert(cache.Snapshot().bytes == 0 && cache.Snapshot().ready == 0);
    assert(cache.Get(6, 12, fresh));
    assert(cache.Snapshot().failed == 1 && cache.Snapshot().bytes == 12);
    Cache disabled{0, 1, Cache::Policy::RecycleIdle};
    assert(!disabled.Get(1, 1, fresh));
}

void PinReady() {
    Cache cache{2, 8, Cache::Policy::RecycleIdle};
    const auto first = [](int key, int value) { return key == 1 && value == 123; };
    const auto fresh = [] { return std::make_shared<const int>(456); };
    assert(!cache.PinReadyIf(first));
    assert(cache.Get(1, 4, [&] {
        // An in-flight result cannot be observed or joined by this lookup.
        assert(!cache.PinReadyIf([](int, int) { return true; }));
        return std::make_shared<const int>(123);
    }));
    assert(cache.Get(2, 4, fresh));
    assert(!cache.PinReadyIf([](int key, int value) { return key == 2 && value == 123; }));
    auto pin = cache.PinReadyIf(first);
    assert(pin && *pin == 123);
    // Protect the matched entry for the entire consumer lifetime.
    assert(cache.Get(3, 4, fresh));
    assert(cache.Contains(1) && !cache.Contains(2) && cache.Contains(3));
    assert(!cache.CanAdmit(8) && !cache.Get(4, 8, fresh));
    pin.reset();
    assert(cache.CanAdmit(8));
    assert(cache.PinReadyIf(first));
    // A transient pin does not promote the oldest entry.
    assert(cache.Get(4, 4, fresh));
    assert(!cache.PinReadyIf(first) && cache.Contains(3) && cache.Contains(4));
    const auto stats = cache.Snapshot();
    assert(stats.ready == 2 && stats.bytes == 8 && stats.evicted == 2);
    assert(stats.builds == 4 && !stats.hits && !stats.joins && stats.rejected == 1);
}

void ReleaseOutsideLock() {
    Cache cache{1, 1, Cache::Policy::RecycleIdle};
    bool released = false;
    assert(cache.Get(1, 1, [&] {
        return Cache::Result(new int(42), [&](const int* p) {
            delete p;
            released = true;
            assert(!cache.Contains(1));
        });
    }));
    assert(cache.Get(2, 1, [&] {
        assert(released);
        return std::make_shared<const int>(7);
    }));
}

void SwitchWorkingSets() {
    constexpr std::size_t capacity = 192, bytes = 32u << 20;
    Cache cache{capacity, bytes, Cache::Policy::RecycleIdle};
    for (int track = 0; track < 6; ++track) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < 150; ++i) {
                const int key = track * 150 + i;
                auto result = cache.Get(key, 160u << 10, [&] {
                    assert(pass == 0);
                    return std::make_shared<const int>(key);
                });
                assert(result && *result == key);
                const auto stats = cache.Snapshot();
                assert(stats.ready <= capacity && stats.bytes <= bytes);
            }
        }
    }
    const auto stats = cache.Snapshot();
    assert(stats.builds == 900 && stats.hits == 900 && !stats.rejected);
    assert(stats.ready == capacity && stats.evicted == 900 - capacity);
}

void PipelineAdmission() {
    // A track can fill the count limit before reaching the input byte cap.
    // The verified draw keeps a copy of the value. Only a job using the
    // cache result directly should pin its slot.
    constexpr std::size_t limit = 768, bytes = 224u << 20;
    constexpr std::size_t small = 256u << 10, large = 608u << 10;
    Cache fixed{limit, bytes};
    Cache rolling{limit, bytes, Cache::Policy::RecycleIdle};
    auto add = [](Cache& cache, int key, std::size_t cost) {
        return cache.Get(key, cost, [=] { return std::make_shared<const int>(key); });
    };
    for (int i = 0; i < int(limit); ++i) {
        assert(add(fixed, i, small));
        assert(add(rolling, i, small));
    }
    const int copy = *add(rolling, 0, small);
    auto pinned = add(rolling, 1, small);
    assert(!fixed.CanAdmit(small) && fixed.Contains(0));
    assert(!rolling.HasRoom(small) && rolling.CanAdmit(small));
    for (int i = limit; i < int(limit) + 262; ++i) {
        assert(!fixed.CanAdmit(large));
        assert(rolling.CanAdmit(large));
        const auto result = add(rolling, i, large);
        assert(result && *result == i);
        const auto stats = rolling.Snapshot();
        assert(stats.ready <= limit && stats.bytes <= bytes && !stats.rejected);
        assert(rolling.Contains(1) && *pinned == 1);
    }
    assert(copy == 0 && rolling.Snapshot().evicted > 262);
    assert(!rolling.CanAdmit(bytes) && !rolling.CanAdmit(bytes + 1));
    pinned.reset();
    assert(rolling.CanAdmit(bytes));
    assert(add(rolling, 9999, bytes));
    const auto stats = rolling.Snapshot();
    assert(stats.ready == 1 && stats.bytes == bytes && stats.evicted == limit + 262);
    assert(!rolling.Contains(0) && copy == 0);
}
} // namespace

int main() {
    Concurrent(true);
    Concurrent(false);
    Concurrent(true, Cache::Policy::RecycleIdle);
    Concurrent(false, Cache::Policy::RecycleIdle);
    RecycleIdle();
    PinReady();
    ReleaseOutsideLock();
    SwitchWorkingSets();
    PipelineAdmission();
    Cache cache{1, 100};
    assert(!cache.Get(1, 1, [] { return Cache::Result{}; }));
    assert(!cache.Get(1, 0, [] { return std::make_shared<const int>(); }));
    assert(!cache.Get(1, std::size_t(-1), [] { return std::make_shared<const int>(); }));
    assert(cache.Snapshot().bytes == 0 && cache.Snapshot().failed == 1);
    assert(cache.Get(2, 1, [] { return std::make_shared<const int>(); }));
    assert(!cache.Get(3, 1, [] { return std::make_shared<const int>(); }));
}
