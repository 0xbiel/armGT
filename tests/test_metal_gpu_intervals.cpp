#include "metal_gpu_intervals.h"
#include "test_check.hpp"

#include <limits>

using namespace armgt::metal;

int main() {
    using enum GpuWork;
    std::vector<GpuCommandTimes> samples;
    ARMGT_CHECK(SummarizeGpuTimings(samples).wall == 0);

    samples = {{3, 5, Graphics}, {1, 4, Graphics}, {2, 6, Present}, {1, 8, InlineCompute}, {5, 6, Ace}};
    auto t = SummarizeGpuTimings(samples);
    ARMGT_CHECK(t.Duration(Graphics) == 5 && t.graphics_active == 4);
    ARMGT_CHECK(t.Duration(Present) == 4 && t.Duration(InlineCompute) == 7);
    ARMGT_CHECK(t.wall == 7 && t.graphics_ace_overlap == 0 && t.missing == 0);

    samples = {{6, 8, Graphics}, {3, 10, Ace}, {2, 4, Ace}, {4, 5, Ace},
               {1, 5, Graphics}, {7, 9, Graphics}, {1, 2, Graphics}, {12, 14, Present}};
    t = SummarizeGpuTimings(samples);
    ARMGT_CHECK(t.wall == 11 && t.graphics_active == 7 && t.ace_active == 8);
    ARMGT_CHECK(t.Duration(Ace) == 10 && t.graphics_ace_overlap == 6);

    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    samples = {{0, 0, Graphics}, {0, 10, Graphics}, {nan, 2, Ace}, {2, 1, Ace},
               {1, nan, Ace}, {1, std::numeric_limits<double>::infinity(), Graphics},
               {4, 9, Graphics}, {5, 7, Ace}};
    t = SummarizeGpuTimings(samples);
    ARMGT_CHECK(t.missing == 6 && t.wall == 5 && t.graphics_ace_overlap == 2);
    return 0;
}
