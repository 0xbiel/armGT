#include "metal_pso_admission.h"
#include "test_check.hpp"

#include <array>
#include <chrono>

namespace {
struct Collide {
    std::size_t operator()(unsigned) const { return 1; }
};
using Demand = armgt::metal::RecentDraws;
using Admission = armgt::metal::RasterPsoAdmission<unsigned, Collide>;
}

int main() {
    using namespace std::chrono_literals;
    const auto t = Demand::Clock::time_point{2s};
    {
        Admission observe(false);
        Demand waiting;
        observe.Blocked(1, t, 3);
        observe.Blocked(1, t + 5ms, 1);
        ARMGT_CHECK(!observe.YieldPrepass(2, t + 10ms));
        observe.Admit(1, t + 20ms, waiting, true);
        ARMGT_CHECK(waiting.Score(t + 20ms) == 0);
        const auto s = observe.TakeStats();
        ARMGT_CHECK(s.full_draws == 4 && s.repeated_batches == 1 && s.cold_prepasses == 1);
        ARMGT_CHECK(s.retries == 1 && s.prepass_retries == 1 && s.retry_weight == 4);
        ARMGT_CHECK(observe.TakeStats().retries == 0);
    }
    {
        Admission q(true);
        q.Blocked(1, t, 0);
        q.Blocked(1, t, 1);
        ARMGT_CHECK(!q.YieldPrepass(2, t));
        q.Blocked(1, t + 25ms, 1);
        ARMGT_CHECK(q.YieldPrepass(2, t + 26ms));
        ARMGT_CHECK(!q.YieldPrepass(1, t + 26ms));
        ARMGT_CHECK(q.TakeStats().repeated_batches == 1);
        Demand road, old, car;
        q.Admit(1, t + 30ms, road, true);
        ARMGT_CHECK(road.Score(t + 30ms) == 2);
        // Original decay phase is t+125 ms, not admission+125 ms.
        road.Record(t + 130ms, 2);
        ARMGT_CHECK(road.Score(t + 130ms) == 3);
        ARMGT_CHECK(!q.YieldPrepass(2, t + 131ms));
        q.Admit(1, t + 135ms, car, false);
        ARMGT_CHECK(car.Score(t + 135ms) == 0);
        car.Record(t + 135ms, 2);
        struct Work { const Demand* demand; };
        std::array jobs{Work{&old}, Work{&car}, Work{&road}};
        unsigned pops = 0;
        for (int i = 0; i < 3; ++i)
            ARMGT_CHECK(armgt::metal::PickLivePipeline(jobs, pops, t + 140ms)->demand == &road);
        ARMGT_CHECK(armgt::metal::PickLivePipeline(jobs, pops, t + 140ms)->demand == &old);
    }
    {
        Admission q(true);
        q.Blocked(1, t, 100);
        q.Blocked(2, t, 2);
        q.Blocked(3, t, 1);
        Demand other, strong;
        q.Admit(2, t + 1ms, other, false);
        ARMGT_CHECK(other.Score(t + 1ms) == 0);
        q.Admit(1, t + 2ms, strong, false);
        ARMGT_CHECK(strong.Score(t + 2ms) == 100);
        ARMGT_CHECK(q.TakeStats().evictions == 1);
    }
    {
        Admission q(true);
        q.Blocked(1, t, 100);
        ARMGT_CHECK(q.YieldPrepass(2, t + 249ms));
        ARMGT_CHECK(!q.YieldPrepass(2, t + 250ms));
        Demand waiting;
        q.Admit(1, t + 251ms, waiting, true);
        ARMGT_CHECK(waiting.Score(t + 251ms) == 0);
        q.Blocked(1, t + 500ms, 100000);
        q.Admit(1, t + 600ms, waiting, true);
        ARMGT_CHECK(waiting.Score(t + 600ms) == 65535);
        ARMGT_CHECK(waiting.Score(t + 751ms) == 0);
    }
}
