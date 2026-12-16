#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_shader_selection.hpp"
#include "metal_pipeline_schedule.h"
#include "test_check.hpp"

#include <atomic>
#include <chrono>
#include <list>
#include <thread>

using namespace armgt;
using namespace std::chrono_literals;

namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Schedule = metal::RasterSchedule;
using Stage = MetalGuestGraphicsStage;
Time Now() { return Time{1s}; }

void CheckFairness() {
    const auto t = Now();
    struct Rank {
        Time submitted;
        unsigned score;
        unsigned Score(Time) const { return score; }
    };
    struct Job { Time enqueued_at; const Rank* demand; };
    const Rank stale{t - 500ms, 999}, old{t - 120ms, 1}, hot{t - 10ms, 30}, newer{t - 75ms, 2};
    std::list<Job> jobs{{t - 61ms, &stale}, {t - 8ms, &old}, {t - 5ms, &hot}, {t - 3ms, &newer}};
    unsigned pops = 0;
    const auto pick = [&](bool fair) {
        return metal::PickShaderRead(jobs, pops, t, 60ms, fair)->demand;
    };
    for (const Rank* want : {&hot, &old, &hot, &newer}) ARMGT_CHECK(pick(true) == want);
    for (const Rank* want : {&hot, &hot, &hot, &newer}) ARMGT_CHECK(pick(false) == want);
    // An original request age never rescues an unsafe, unrefreshed snapshot.
    jobs.erase(std::next(jobs.begin()));
    ARMGT_CHECK(pick(true) == &hot);
    ARMGT_CHECK(pick(true) == &newer);
}

void CheckPriority() {
    struct Code {
        std::size_t hash, words;
        std::size_t Hash() const { return hash; }
        std::size_t size() const { return words; }
    };
    struct Job { Code fragment_spirv; const metal::RecentDraws* demand; };
    const auto t = Now();
    metal::RecentDraws oldest, hot, less, idle;
    oldest.Record(t, 1);
    hot.Record(t, 70);
    less.Record(t, 3);
    std::list<Job> jobs{{{11, 45000}, &oldest}, {{22, 52000}, &hot},
                        {{33, 44000}, &less}, {{44, 50000}, &idle}};
    Schedule rank;
    ARMGT_CHECK(rank.Estimate(11, 45000) == Schedule::Unknown);
    ARMGT_CHECK(rank.Estimate(22, 512) == Schedule::Small);
    ARMGT_CHECK(rank.Estimate(0, 0) == Schedule::Recent);
    rank.RecordedStage(33);
    rank.Prepared(44);
    unsigned pops = 0;
    const auto pick = [&] { return rank.Pick(jobs, pops, t)->fragment_spirv.hash; };
    for (unsigned want : {22, 33, 22, 11}) ARMGT_CHECK(pick() == want);
    rank.Start(22);
    rank.Start(22);
    ARMGT_CHECK(pick() == 33);
    rank.Finish(22, false);
    ARMGT_CHECK(pick() == 33 && pick() == 33);
    rank.Finish(22, true);
    ARMGT_CHECK(rank.Estimate(22, 52000) == Schedule::Recent);
    ARMGT_CHECK(pick() == 11 && pick() == 22 && pick() == 22);
    rank.Prepared(22 + 2048);
    ARMGT_CHECK(rank.Estimate(22, 52000) == Schedule::Unknown);
    ARMGT_CHECK(pick() == 22 && pick() == 11);
    ARMGT_CHECK(jobs.size() == 4);
}

void CheckPrepared() {
    struct Code {
        std::size_t hash, words;
        std::size_t Hash() const { return hash; }
        std::size_t size() const { return words; }
    };
    struct Job {
        Code vertex_spirv, fragment_spirv;
        const metal::RecentDraws* demand;
        bool guest_bindings = true;
        bool flip_vertex_y = false;
        bool catalog_match = false;
    };
    const auto t = Now();
    metal::RecentDraws cold, hot, sparse;
    cold.Record(t, 1);
    hot.Record(t, 50);
    sparse.Record(t, 1);
    std::list<Job> queue{{{1, 70}, {11, 6000}, &cold},
                         {{2, 90}, {22, 5000}, &hot},
                         {{3, 75}, {33, 6500}, &sparse},
                         {{4, 55}, {44, 7500}, &sparse}};
    metal::ArchiveShapes hints;
    static_assert(sizeof(hints) <= 16 * 1024);
    ARMGT_CHECK(!hints.Matches(55, 7500, false));
    hints.Add(55, 7500, false);
    ARMGT_CHECK(hints.Matches(55, 7500, false));
    ARMGT_CHECK(!hints.Matches(55, 7500, true));
    Schedule rank;
    rank.Prepared(33);
    ARMGT_CHECK(rank.Classify(queue.back(), &hints) == Schedule::CatalogCandidate);
    ARMGT_CHECK(rank.Classify(queue.back(), nullptr) == Schedule::Unknown);
    queue.back().guest_bindings = false;
    ARMGT_CHECK(rank.Classify(queue.back(), &hints) == Schedule::Unknown);
    queue.back().guest_bindings = true;
    unsigned pops = 0;
    const auto pick = [&](const metal::ArchiveShapes* h) {
        return rank.PickPrepared(queue, pops, t + 300ms, h)->fragment_spirv.hash;
    };
    // Expired demand still leaves the catalog candidate eligible.
    for (unsigned want : {44, 44, 44, 11}) ARMGT_CHECK(pick(&hints) == want);
    rank.Start(44);
    for (unsigned want : {33, 33, 22, 11})
        ARMGT_CHECK(rank.PickPrepared(queue, pops, t, &hints)->fragment_spirv.hash == want);
    rank.Finish(44, false);
    for (unsigned want : {33, 33, 22, 11})
        ARMGT_CHECK(rank.PickPrepared(queue, pops, t, nullptr)->fragment_spirv.hash == want);
    // A false positive is one ordinary queued job. No work is removed
    // by selection, and no stage or result is treated as reusable.
    queue.back().fragment_spirv.hash = 999;
    ARMGT_CHECK(pick(&hints) == 999);
    ARMGT_CHECK(queue.size() == 4 && rank.Estimate(999, 7500) == Schedule::Unknown);
    // A matching size alone does not qualify for the catalog worker.
    ARMGT_CHECK(rank.PickCatalog(queue, t) == queue.end());
    queue.back().catalog_match = true;
    ARMGT_CHECK(rank.PickCatalog(queue, t)->fragment_spirv.hash == 999);
    pops = 0;
    auto live = [&] { return rank.PickLive(queue, pops, t)->fragment_spirv.hash; };
    for (unsigned want : {999, 33, 22, 11}) ARMGT_CHECK(live() == want);
    rank.Start(999);
    for (unsigned want : {33, 33, 22, 11}) ARMGT_CHECK(live() == want);
    rank.Finish(999, false);
    std::next(queue.begin())->catalog_match = true;
    ARMGT_CHECK(rank.PickCatalog(queue, t)->fragment_spirv.hash == 22);
    ARMGT_CHECK(rank.PickCatalog(queue, t + 300ms)->fragment_spirv.hash == 22);
    queue.clear();
    ARMGT_CHECK(rank.PickCatalog(queue, t) == queue.end());
}

void CheckBurst() {
    std::atomic<bool> reading{}, release{}, busy{};
    std::atomic<unsigned> active{}, peak{}, helped{}, assisted{}, warmed{};
    GuestMemoryMap guest;
    MetalShaderInputMemory memory{guest};
    MetalGraphicsProgramCompilers::Parallel helpers;
    helpers.memory = &memory;
    helpers.raster = [&](const auto&, const MetalGuestDraw& draw, std::string&) {
        ARMGT_CHECK(reading && busy);
        const auto n = ++active;
        auto high = peak.load();
        while (high < n && !peak.compare_exchange_weak(high, n)) {}
        const auto deadline = Clock::now() + 3s;
        while (!release && Clock::now() < deadline) std::this_thread::sleep_for(100us);
        ARMGT_CHECK(release && reading && n <= 3);
        MetalVerifiedRasterPrograms result{};
        result.vertex.program.spirv = {draw.state.Program(Stage::Vs).Resources2()};
        --active;
        return std::optional{std::move(result)};
    };
    helpers.warm_raster = [&](const auto&, const auto&) {
        ++warmed;
    };
    helpers.assist_raster = [&] {
        if (++assisted > 4) return false;
        ++helped;
        return true;
    };
    std::vector<MetalVerifiedRasterPrograms> ready;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    {
        auto set_reading = [&](bool b) {
            ARMGT_CHECK(!active);
            reading = b;
        };
        MetalAsyncProgramCompiler compiler(6, helpers, [&](bool b) { busy = b; },
                                            set_reading, Now, false, false, true, true);
        auto wait = [&](auto complete) {
            const auto deadline = Clock::now() + 3s;
            while (!complete() && Clock::now() < deadline) {
                compiler.Merge(ready, patches, nullptr);
                std::this_thread::sleep_for(100us);
            }
            ARMGT_CHECK(complete());
        };
        wait([&] { return helped == 4; });
        MetalGuestDraw draw{};
        auto& vs = draw.state.programs[static_cast<std::size_t>(Stage::Vs)];
        for (unsigned i = 1; i <= 18; ++i) {
            vs.words[3] = i;
            ARMGT_CHECK(compiler.Defer(draw, false));
            if (i == 1) wait([&] { return active == 1; });
            if (i == 4) ARMGT_CHECK(active == 1);
        }
        wait([&] { return active == 3; });
        ARMGT_CHECK(peak == 3 && busy && reading);
        release = true;
        wait([&] { return !compiler.Busy(); });
        ARMGT_CHECK(!busy && !reading && !active && warmed == 18 && ready.size() == 18);
        const auto stats = compiler.TakeStats();
        ARMGT_CHECK(stats.built == 18 && stats.enqueued == 18 && !stats.failed);
    }
    // An idle worker can donate several turns, with no extra compiler threads.
    ARMGT_CHECK(helped == 4);
}
} // namespace

int main() {
    CheckFairness();
    CheckPriority();
    CheckPrepared();
    CheckBurst();
}
