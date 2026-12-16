#include "metal_archive_blocks.h"
#include "metal_archive_prime.h"
#include <string>
#include "test_check.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

using armgt::pipeline_catalog::ArchiveBlocks;

int main() {
    using Plan = armgt::pipeline_catalog::ArchivePrimePlan;
    const std::string a(64, 'a'), b(64, 'b'), c(64, 'c'), d(64, 'd');
    ARMGT_CHECK(!Plan::Parse("") && !Plan::Parse(a + ",") && !Plan::Parse(a + "," + a));
    ARMGT_CHECK(!Plan::Parse(a + ",../bad") && !Plan::Parse(std::string(64, 'z')));
    ARMGT_CHECK(!Plan::Parse(std::string(Plan::kEncoded + 1, '0')));
    const auto plan = Plan::Parse(a + "," + b + "," + c + "," + d);
    ARMGT_CHECK(plan && plan->count == 4 && plan->digests[0][12] == 0xaa);
    // Digests moved into a new order. The first two now share a block.
    const auto moved = [&](std::size_t i) {
        Plan::Digest h{};
        h.fill(i == 4 ? 0xaa : i == 5 ? 0xbb : i == 1 ? 0xdd : 0xff);
        return h;
    };
    unsigned called = 0;
    const auto available = [&](std::size_t index, std::size_t bytes) {
        ARMGT_CHECK(bytes == 8 && index == (called ? 1 : 4));
        return ++called == 1;
    };
    const auto always = [] { return true; };
    const auto size = [](std::size_t) { return std::size_t{8}; };
    auto metrics = plan->Run(8, 2, moved, size, available, always);
    ARMGT_CHECK(metrics.matched == 3 && metrics.attempts == 2 && metrics.available == 1 &&
                metrics.bytes == 16 && called == 2);
    metrics = plan->Run(8, 2, moved, size, available, [] { return false; });
    ARMGT_CHECK(!metrics.matched && !metrics.attempts && !metrics.bytes);
    metrics = plan->Run(8, 2, moved, [](std::size_t) { return Plan::kBytes + 1; }, available, always);
    ARMGT_CHECK(metrics.matched == 3 && !metrics.attempts);
    metrics = plan->Run(4, 1, [&](std::size_t i) { return plan->digests[i]; },
                        [](std::size_t) { return std::size_t{14u << 20}; },
                        [](std::size_t, std::size_t) { return true; }, always);
    ARMGT_CHECK(metrics.attempts == 2 && metrics.available == 2 && metrics.bytes == (28u << 20));

    // Four units in total. Hits skip file metadata and loader work.
    ArchiveBlocks<unsigned, 5, 2, 4> weighted;
    unsigned measurements = 0, loads = 0;
    auto charged = [&](unsigned key, unsigned bytes) {
        return weighted.GetBudgeted(key, [&] { ++measurements; return bytes; },
            [&](std::size_t allowance) {
                ++loads;
                ARMGT_CHECK(allowance == bytes);
                return key;
            });
    };
    ARMGT_CHECK(charged(10, 1) == 10 && charged(11, 1) == 11 && charged(12, 2) == 12);
    ARMGT_CHECK(charged(10, 1) == 10 && measurements == 3 && loads == 3);
    // New two-unit entry needs both oldest records evicted to fit.
    ARMGT_CHECK(charged(13, 2) == 13 && charged(10, 1) == 10 && loads == 4);
    ARMGT_CHECK(charged(11, 1) == 11 && loads == 5);
    ARMGT_CHECK(charged(12, 2) == 12 && loads == 6);
    ARMGT_CHECK(!charged(14, 5) && loads == 6);
    ARMGT_CHECK(charged(15, 4) == 15 && loads == 7);
    ARMGT_CHECK(weighted.GetBudgeted(16, []() -> std::size_t { throw 1; },
                                     [](std::size_t) { return 16u; }) == 0u);
    ARMGT_CHECK(weighted.GetBudgeted(16, [] { return 2u; },
                                     [](std::size_t) -> unsigned { throw 1; }) == 0u);
    ARMGT_CHECK(!charged(16, 2) && loads == 7);

    // Weighted contention across more keys than slots. Check both budget
    // and simultaneous loader limits while a peer can be waiting for space.
    ArchiveBlocks<unsigned, 7, 3, 6> priced;
    std::array<std::thread, 6> contenders;
    std::atomic_uint charged_now{}, opening{};
    for (unsigned i = 0; i < contenders.size(); ++i) {
        contenders[i] = std::thread([&, i] {
            for (unsigned j = 0; j < 128; ++j) {
                const auto n = (i + j * 5) % 13u;
                const auto result = priced.GetBudgeted(n, [&] { return n % 5 + 1; },
                    [&](std::size_t allowance) {
                        ARMGT_CHECK(allowance == n % 5 + 1);
                        ARMGT_CHECK(++opening <= 3 && (charged_now += allowance) <= 6);
                        std::this_thread::yield();
                        charged_now -= allowance;
                        --opening;
                        return n + 17;
                    });
                ARMGT_CHECK(result == n + 17);
            }
        });
    }
    for (auto& t : contenders) t.join();
    ARMGT_CHECK(!charged_now.load() && !opening.load());

    // Recency, negative hits and errors all share the same lifetime bound.
    ArchiveBlocks<std::shared_ptr<unsigned>, 2> retained;
    unsigned calls = 0;
    auto fetch = [&](unsigned n) {
        return retained.Get(n, [&] {
            ++calls;
            if (n == 7) throw 1;
            return n ? std::make_shared<unsigned>(n) : std::shared_ptr<unsigned>{};
        });
    };
    auto owner = fetch(5);
    ARMGT_CHECK(owner && !fetch(0) && fetch(5) == owner && !fetch(7));
    ARMGT_CHECK(!fetch(7) && calls == 3);
    ARMGT_CHECK(!fetch(0) && calls == 4);
    ARMGT_CHECK(*owner == 5 && fetch(5) != owner && calls == 5);

    // Hold every loader inside the callback until all four have entered.
    // A global disk lock would fail this test. Concurrent readers of the
    // same block must all get the same successful or failed result.
    ArchiveBlocks<unsigned, 4> blocks;
    std::mutex mutex;
    std::condition_variable cv;
    std::array<std::atomic_uint, 4> starts{};
    unsigned loading = 0;
    bool release = false;
    std::array<std::thread, 16> readers;
    for (unsigned i = 0; i < readers.size(); ++i) {
        readers[i] = std::thread([&, n = i % 4] {
            auto result = blocks.Get(n, [&] {
                ++starts[n];
                std::unique_lock lock(mutex);
                ++loading;
                cv.notify_all();
                cv.wait(lock, [&] { return release; });
                if (n == 2) throw 1;
                return n + 1;
            });
            ARMGT_CHECK(result == (n == 2 ? 0 : n + 1));
        });
    }
    {
        std::unique_lock lock(mutex);
        ARMGT_CHECK(cv.wait_for(lock, std::chrono::seconds(5), [&] { return loading == 4; }));
        release = true;
    }
    cv.notify_all();
    for (auto& t : readers) t.join();
    for (auto& n : starts) ARMGT_CHECK(n == 1);

    // More keys than slots, many more threads than slots. Exercise eviction,
    // the wait for a free slot, and publication under contention.
    ArchiveBlocks<unsigned, 2> contested;
    std::atomic_uint busy{};
    for (unsigned i = 0; i < readers.size(); ++i) {
        readers[i] = std::thread([&, i] {
            for (unsigned j = 0; j < 256; ++j) {
                const unsigned n = (i + j * 3) % 11;
                const auto result = contested.Get(n, [&] {
                    ARMGT_CHECK(++busy <= 2);
                    std::this_thread::yield();
                    --busy;
                    return n + 13;
                });
                ARMGT_CHECK(result == n + 13);
            }
        });
    }
    for (auto& t : readers) t.join();
    ARMGT_CHECK(!busy.load());
}
