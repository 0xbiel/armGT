#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_shader_selection.hpp"
#include "metal_fragment_hints.h"
#include "test_check.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <thread>

using namespace armgt;
using namespace std::chrono_literals;

namespace {
using Stage = MetalGuestGraphicsStage;
using Clock = std::chrono::steady_clock;
std::atomic<unsigned> clock_ms{1000};
Clock::time_point ReadClock() {
    return Clock::time_point{std::chrono::milliseconds{clock_ms.load()}};
}

enum class Scenario { NoMarker, Racing, Fresh, Single, Repeated, Refreshed, Blocked, Expired, Shutdown };

void CheckQueue(Scenario scenario, unsigned limit) {
    clock_ms = 1000;
    const bool pressure = scenario == Scenario::Blocked || scenario == Scenario::Expired;
    std::atomic<bool> blocked{}, release{}, entered{}, stopped{};
    std::atomic<unsigned> calls{}, groups{}, members{};
    GuestMemoryMap guest;
    const MetalShaderInputMemory memory{guest};
    MetalGraphicsProgramCompilers::Parallel helpers{};
    helpers.memory = &memory;
    if (scenario != Scenario::NoMarker)
        helpers.race_loading = [&] { return scenario != Scenario::Racing; };
    helpers.raster = [&](const auto&, const MetalGuestDraw& draw, std::string&) {
        MetalVerifiedRasterPrograms built{};
        const auto& vs = draw.state.Program(Stage::Vs);
        built.vertex.srt.emplace().dword_count = 16;
        if (pressure)
            built.vertex.program.user_registers = {{0, 0xffffffffu, vs.UserData().front()}};
        // These synthetic words identify jobs. This test never submits them to a compiler.
        MetalShaderWords::Words words(5000, 0);
        words[0] = vs.Resources2();
        built.fragment.emplace().program.spirv = MetalShaderWords(std::move(words));
        return std::optional{std::move(built)};
    };
    helpers.warm_raster = [&](const MetalGuestDraw& draw, const MetalVerifiedRasterPrograms& verified) {
        ++calls;
        const auto own = draw.state.Program(Stage::Vs).Resources2();
        ARMGT_CHECK(verified.fragment && verified.fragment->program.spirv.Get()[0] == own);
        if (const auto* hints = metal::FragmentHintScope::Consume()) {
            ++groups;
            members += hints->count;
            ARMGT_CHECK(hints->Active() && hints->count == limit - 1 && !metal::FragmentHintScope::Available());
            for (unsigned i = 0; i < hints->count; i++) {
                const auto& words = hints->stages[i].Get();
                ARMGT_CHECK(words.size() == 5000 && words[0] != own && words[0] >= 2 && words[0] <= 41);
                for (unsigned j = 0; j < i; j++)
                    ARMGT_CHECK(hints->stages[j].Get()[0] != words[0]);
            }
            if (scenario == Scenario::Shutdown) {
                entered = true;
                const auto deadline = Clock::now() + 3s;
                while (hints->Active() && Clock::now() < deadline)
                    std::this_thread::sleep_for(100us);
                ARMGT_CHECK(!hints->Active());
                stopped = true;
            }
        }
        if (own == 1) {
            blocked = true;
            const auto deadline = Clock::now() + 3s;
            while (!release && Clock::now() < deadline)
                std::this_thread::sleep_for(100us);
            ARMGT_CHECK(release);
        }
    };
    std::vector<MetalVerifiedRasterPrograms> ready;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    bool reading = false;
    auto compiler = std::make_unique<MetalAsyncProgramCompiler>(
        1, helpers, std::function<void(bool)>{}, [&](bool v) { reading = v; }, ReadClock);
    MetalGuestDraw draw{};
    auto& vs = draw.state.programs[static_cast<std::size_t>(Stage::Vs)];
    const auto submit = [&](unsigned id) {
        vs.words[3] = id;
        ARMGT_CHECK(compiler->Defer(draw, false));
    };
    const auto wait = [&](auto pending) {
        const auto deadline = Clock::now() + 3s;
        while (pending() && Clock::now() < deadline) {
            compiler->Merge(ready, patches, nullptr);
            if (pending())
                std::this_thread::sleep_for(100us);
        }
        ARMGT_CHECK(!pending());
    };
    submit(1);
    wait([&] { return !blocked || reading; });
    for (unsigned i = 2; i <= (pressure ? 17u : 41u); ++i)
        submit(i);
    wait([&] { return reading; });
    ARMGT_CHECK(!metal::FragmentHintScope::Available() && ready.empty());

    if (pressure) {
        vs.words[4] = 1;
        for (unsigned id = 2; id <= 17; ++id)
            submit(id);
        wait([&] { return reading; });
        clock_ms = 1400;
        // A third variant exceeds the discovery cap and marks the family as blocked.
        vs.words[4] = 2;
        for (unsigned id = 2; id <= 17; ++id)
            submit(id);
        if (scenario == Scenario::Expired)
            clock_ms = 1651;
    } else if (scenario == Scenario::Repeated) {
        for (unsigned id = 2; id <= 41; ++id)
            submit(id);
        clock_ms = 1249;
    } else {
        clock_ms = scenario == Scenario::Fresh ? 1124 : scenario == Scenario::Single ? 1125 : 1400;
        if (scenario == Scenario::Refreshed)
            for (unsigned id = 2; id <= 41; ++id)
                submit(id);
    }
    release = true;
    if (scenario == Scenario::Shutdown) {
        wait([&] { return !entered; });
        compiler.reset();
        ARMGT_CHECK(stopped && calls == 2 && !reading);
        return;
    }
    wait([&] { return compiler->Busy(); });
    const auto stats = compiler->TakeStats();
    const auto jobs = pressure ? 33u : 41u;
    ARMGT_CHECK(ready.size() == jobs && patches.empty() && calls == jobs);
    ARMGT_CHECK(stats.base_limit_misses == (pressure ? 16u : 0u));
    ARMGT_CHECK(stats.enqueued == jobs && stats.built == jobs && !stats.failed && !stats.SerialFallbacks());
    const auto expected = !limit ? 0u : scenario == Scenario::Single ? 16u : scenario == Scenario::Expired ? 8u : 0u;
    ARMGT_CHECK(groups == expected && members == (expected ? (limit - 1) * expected : 0u));
}
} // namespace

int main(int argc, char** argv) {
    ARMGT_CHECK(argc == 2);
    setenv("ARMGT_METAL_FRAGMENT_BATCH", argv[1], 1);
    const std::string_view flag{argv[1]};
    const unsigned limit = flag == "2" ? 2 : flag == "3" ? 3 : flag == "4" ? 4 : 0;
    ARMGT_CHECK(metal::FragmentHints::Limit() == limit);
    for (const auto scenario : {Scenario::NoMarker, Scenario::Racing, Scenario::Fresh, Scenario::Single,
                                Scenario::Repeated, Scenario::Refreshed, Scenario::Blocked, Scenario::Expired})
        CheckQueue(scenario, limit);
    if (limit)
        CheckQueue(Scenario::Shutdown, limit);
}
