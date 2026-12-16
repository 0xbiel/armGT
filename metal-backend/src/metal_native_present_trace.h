#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace armgt {

class NativePresentTrace {
public:
    struct Extent {
        std::size_t width, height;
        bool operator==(const Extent&) const = default;
    };

    NativePresentTrace(std::FILE* output, std::uint64_t arm_ns, bool live_perf)
        : output(output, std::fclose), arm_ns(arm_ns), live_perf(live_perf) {
        scanouts.reserve(kMaxScanouts);
    }

    std::uint64_t Submit(std::uint64_t submit_ns, Extent source, Extent drawable) {
        std::scoped_lock lock(mutex);
        if (scanouts.size() == kMaxScanouts) {
            if (!first_untracked_submit_ns) first_untracked_submit_ns = submit_ns;
            return 0;
        }
        if (scanouts.empty() || scanouts.back().source != source || scanouts.back().drawable != drawable) {
            std::fprintf(stderr, "[armgt-native-size] seq=%zu source=%zux%zu drawable=%zux%zu\n",
                         scanouts.size() + 1, source.width, source.height, drawable.width, drawable.height);
        }
        scanouts.push_back({submit_ns, std::nullopt, source, drawable});
        ++pending;
        return scanouts.size();
    }

    void Resolve(std::uint64_t sequence, std::uint64_t present_ns) {
        std::scoped_lock lock(mutex);
        auto& scanout = scanouts[sequence - 1];
        if (scanout.present_ns) return;
        scanout.present_ns = present_ns;
        if (present_ns && !first_visible) {
            first_visible = true;
            std::fprintf(stderr, "[armgt-native-first] seq=%llu present_ns=%llu\n",
                         static_cast<unsigned long long>(sequence),
                         static_cast<unsigned long long>(present_ns));
        }
        // The complete trace is written on shutdown. Expose native drawable timestamps
        // during a benchmark so the controller can gate input on actual presentation.
        if (live_perf && !present_ns) {
            std::fprintf(stderr, "[armgt-native-dropped] seq=%llu\n", static_cast<unsigned long long>(sequence));
        } else if (live_perf) {
            std::fprintf(stderr, "[armgt-native-shown] seq=%llu present_ns=%llu\n",
                         static_cast<unsigned long long>(sequence),
                         static_cast<unsigned long long>(present_ns));
        }
        if (--pending == 0) drained.notify_one();
    }

    bool Close(std::uint64_t close_ns) {
        std::unique_lock lock(mutex);
        drained.wait_for(lock, std::chrono::milliseconds(500), [this] { return pending == 0; });
        std::fprintf(output.get(), "schema=native_metal_present_v1\n"
                     "header clock=mach_absolute_time_ns arm_ns=%llu close_ns=%llu\n",
                     static_cast<unsigned long long>(arm_ns),
                     static_cast<unsigned long long>(close_ns));
        for (std::size_t index = 0; index < scanouts.size(); ++index) {
            const auto& scanout = scanouts[index];
            std::fprintf(output.get(), "scanout seq=%zu submit_ns=%llu present_ns=", index + 1,
                         static_cast<unsigned long long>(scanout.submit_ns));
            if (scanout.present_ns) {
                std::fprintf(output.get(), "%llu",
                             static_cast<unsigned long long>(*scanout.present_ns));
            } else {
                std::fputs("unresolved", output.get());
            }
            std::fprintf(output.get(), " source=%zux%zu drawable=%zux%zu\n",
                         scanout.source.width, scanout.source.height,
                         scanout.drawable.width, scanout.drawable.height);
        }
        std::fprintf(output.get(), "end rows=%zu first_untracked_submit_ns=%llu\n", scanouts.size(),
                     static_cast<unsigned long long>(first_untracked_submit_ns));
        const auto failed = std::ferror(output.get());
        return std::fclose(output.release()) == 0 && !failed;
    }

private:
    struct Scanout {
        std::uint64_t submit_ns;
        std::optional<std::uint64_t> present_ns;
        Extent source, drawable;
    };

    static constexpr std::size_t kMaxScanouts = 65536;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> output;
    const std::uint64_t arm_ns;
    std::mutex mutex;
    std::condition_variable drained;
    std::vector<Scanout> scanouts;
    const bool live_perf;
    bool first_visible = false;
    std::size_t pending = 0;
    std::uint64_t first_untracked_submit_ns = 0;
};

} // namespace armgt
