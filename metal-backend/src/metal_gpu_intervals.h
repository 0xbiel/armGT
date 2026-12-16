#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace armgt::metal {

// These are Metal command-buffer lifetimes, in seconds. A lifetime can include
// GPU waits. Intersecting two lifetimes does not measure concurrent ALU occupancy.
enum class GpuWork : unsigned { Graphics, Ace, InlineCompute, Present };

struct GpuCommandTimes {
    double start;
    double end;
    GpuWork work;
};

struct GpuTimingSummary {
    std::array<double, 4> duration{};
    double wall{};
    double graphics_active{};
    double ace_active{};
    double graphics_ace_overlap{};
    std::size_t missing{};

    double Duration(GpuWork work) const { return duration[static_cast<unsigned>(work)]; }
};

// Completion handlers can run in any order. Merge intervals per engine before
// computing |G ∩ A| = |G| + |A| - |G ∪ A|. In particular two overlapping GFX
// buffers, inline dispatches and presentation must never count as ACE overlap.
inline GpuTimingSummary SummarizeGpuTimings(std::vector<GpuCommandTimes>& intervals) {
    struct ActiveTime {
        double end{};
        double duration{};

        void Add(double lo, double hi) {
            if (hi <= end) return;
            duration += hi - std::max(lo, end);
            end = hi;
        }
    };
    GpuTimingSummary result;
    const auto valid_end = std::partition(intervals.begin(), intervals.end(), [](const auto& t) {
        return t.start > 0 && t.end > t.start && std::isfinite(t.end);
    });
    result.missing = intervals.end() - valid_end;
    std::sort(intervals.begin(), valid_end, [](const auto& a, const auto& b) {
        return a.start < b.start;
    });
    ActiveTime all, graphics, ace, both;
    for (auto it = intervals.begin(); it != valid_end; ++it) {
        const auto [start, end, work] = *it;
        result.duration[static_cast<unsigned>(work)] += end - start;
        all.Add(start, end);
        if (work == GpuWork::Graphics || work == GpuWork::Ace) {
            (work == GpuWork::Graphics ? graphics : ace).Add(start, end);
            both.Add(start, end);
        }
    }
    result.wall = all.duration;
    result.graphics_active = graphics.duration;
    result.ace_active = ace.duration;
    result.graphics_ace_overlap = std::clamp(graphics.duration + ace.duration - both.duration,
                                             0.0, std::min(graphics.duration, ace.duration));
    return result;
}

} // namespace armgt::metal
