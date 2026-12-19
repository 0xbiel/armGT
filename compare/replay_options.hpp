#pragma once

#include "replay_workload.hpp"
#include "armgt/process_usage.h"

#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <map>
#include <mutex>
#include <thread>
#include <crt_externs.h>

namespace armgt::compare {

struct Options {
    fs::path workload, output, capture;
    std::string mode, captureStage = "raster";
    unsigned warmup = 0, iterations = 1;
    U64 captureDraw = 0, captureCount = 1;
    std::map<std::string, std::string> features;

    void Parse(int argc, char** argv) {
        std::vector<std::string_view> seen;
        for (int i = 1; i < argc; i += 2) {
            Require(i + 1 < argc, "Option missing a value");
            std::string_view key(argv[i]), value(argv[i + 1]);
            Require(!value.empty(), "Empty option value");
            if (key == "--feature") {
                constexpr std::string_view prefix = "ARMGT_DIRECT_";
                const auto eq = value.find('=');
                Require(eq != value.npos && value.starts_with(prefix) && eq > prefix.size() &&
                            (value.substr(eq + 1) == "1" || value.substr(eq + 1) == "0"),
                        "Expected --feature ARMGT_DIRECT_<name>=0 or 1");
                const auto suffix = value.substr(prefix.size(), eq - prefix.size());
                Require(Allowed(suffix) && features.emplace(value.substr(0, eq), value.substr(eq + 1)).second,
                        "Unknown or duplicate Direct feature");
                continue;
            }
            Require(std::ranges::find(seen, key) == seen.end(), "Duplicate option");
            seen.push_back(key);
            if (key == "--workload") workload = value;
            else if (key == "--output") output = value;
            else if (key == "--mode") mode = value;
            else if (key == "--capture-output") capture = value;
            else if (key == "--capture-stage") captureStage = value;
            else if (key == "--capture-draw" || key == "--capture-count") {
                auto& n = key == "--capture-draw" ? captureDraw : captureCount;
                const auto end = value.data() + value.size();
                const auto [cursor, ec] = std::from_chars(value.data(), end, n);
                Require(ec == std::errc{} && cursor == end && captureCount > 0 && captureCount <= 64,
                        "Invalid capture draw or count");
            } else if (key == "--warmup" || key == "--iterations") {
                auto& n = key == "--warmup" ? warmup : iterations;
                const auto end = value.data() + value.size();
                const auto [cursor, ec] = std::from_chars(value.data(), end, n);
                Require(ec == std::errc{} && cursor == end && n <= 1000 && (n || key == "--warmup"),
                        "Invalid iteration count");
            } else throw std::runtime_error("Unknown replay option");
        }
        Require(!workload.empty() && !output.empty() &&
                    (mode == "legacy" || mode == "direct" || mode == "hybrid"),
                "Expected --workload DIR --output DIR --mode legacy|direct|hybrid");
#if ARMGT_COMPARE_DIRECT_ONLY
        Require(mode == "direct", "This replay build supports only Direct");
#endif
        if (!capture.empty()) {
            Require(mode == "legacy" && warmup == 0 && iterations == 1,
                    "Capture requires a single legacy replay without warmup");
            Require(captureStage == "raster" || (captureStage == "compute" && captureCount == 1),
                    "Expected raster or one compute dispatch for capture");
            Require(capture.is_absolute() && capture.has_filename() && fs::is_directory(capture.parent_path()) &&
                        !fs::exists(fs::symlink_status(capture)), "Capture needs a new absolute directory path");
            const auto directory = fs::canonical(capture.parent_path());
            for (auto parent = directory; parent.has_relative_path(); parent = parent.parent_path()) {
                if (!fs::exists(parent / ".git")) continue;
                const auto relative = directory.lexically_relative(parent);
                Require(!relative.empty() && *relative.begin() == "local" &&
                            fs::exists(parent / "compare/replay.mm"), "Keep private captures out of source control");
                break;
            }
        } else {
            Require(std::ranges::find(seen, "--capture-draw") == seen.end() &&
                        std::ranges::find(seen, "--capture-stage") == seen.end() &&
                        std::ranges::find(seen, "--capture-count") == seen.end(),
                    "Capture selectors need --capture-output");
        }
    }

    NSDictionary* ConfigureEnvironment() const {
        // Remove paths to live caches, recording hooks and app overrides before
        // evaluating any renderer static settings. This process runs one mode.
        std::vector<std::string> inherited;
        for (auto p = *_NSGetEnviron(); *p; ++p) {
            const std::string_view entry(*p);
            if (entry.starts_with("ARMGT_")) inherited.emplace_back(entry.substr(0, entry.find('=')));
        }
        for (const auto& key : inherited) Require(!::unsetenv(key.c_str()), "Cannot clear renderer environment");
        std::map<std::string, std::string> flags{
            {"ARMGT_METAL_COMPILE_THREADS", "1"}, {"ARMGT_METAL_ASYNC_SHADER_THREADS", "1"}};
        if (mode != "legacy") {
            for (auto key : enabled) flags[std::string("ARMGT_DIRECT_") + key] = "1";
            for (const auto& [key, value] : features) flags[key] = value;
        }
        auto* result = [NSMutableDictionary dictionary];
        for (const auto& [key, value] : flags) {
            Require(!::setenv(key.c_str(), value.c_str(), 1), "Cannot configure replay environment");
            result[@(key.c_str())] = @(value.c_str());
        }
        if (!capture.empty()) {
            Require(!fs::exists(fs::symlink_status(capture)) &&
                        !::setenv("ARMGT_COMPARE_CAPTURE_DIR", capture.c_str(), 1) &&
                        !::setenv("ARMGT_COMPARE_CAPTURE_STAGE", captureStage.c_str(), 1) &&
                        !::setenv("ARMGT_COMPARE_CAPTURE_FRAME", "0", 1) &&
                        !::setenv("ARMGT_COMPARE_CAPTURE_DRAW", std::to_string(captureDraw).c_str(), 1) &&
                        !::setenv("ARMGT_COMPARE_CAPTURE_COUNT", std::to_string(captureCount).c_str(), 1),
                    "Cannot arm capture");
        }
        return result;
    }

private:
    // The Direct color-source test profile with the additional depth routes.
    // Keep diagnostic file paths and cache directories out of both lists.
    static constexpr const char* enabled[]{
        "VERTEX", "PS_UMA", "COLOR_SOURCE", "COLOR_REGION", "RETAINED_COLOR", "REBOUND_COLOR",
        "ARCHIVED_COLOR", "REBOUND_COMPUTE", "MIP_VIEW", "DENSE_RANGES", "COMPUTE_SOURCE",
        "COMPUTE_VOLUME", "COLOR_LUT", "FLOAT_DEPTH", "HTILE_ARRAY", "SPARSE_DEPTH_TARGET",
        "RASTER_DEPTH", "CUBE_ARRAYS", "CUBE_PREFIX", "COMPUTE_CUBE_COPY", "COMPUTE_CUBE",
        "COMPUTE_ACE", "MIP_CHAIN", "CPU_MIP_TARGET", "DEPTH_EXPORT", "DEPTH_ONLY",
        "FLOAT_TARGETS", "READONLY_DEPTH"};
    static bool Allowed(std::string_view suffix) {
        static constexpr const char* optional[]{
            "ARRAY_COLOR", "ARRAY_TARGETS", "BGR10_COLOR", "BGRA_COLOR", "COLOR_AFTER_DEPTH", "COMBINE_STAGES",
            "COMPUTE_COVERAGE", "COMPUTE_CUBE_CONVOLVE", "COMPUTE_CUBE_FILTER", "COMPUTE_DEPTH", "COMPUTE_DEPTH_COVERAGE",
            "COMPUTE_FILTER", "COMPUTE_MIP_TAIL", "COMPUTE_REDUCTION", "COMPUTE_SKY", "CPU_COLOR_SEED",
            "CUBE_PUBLICATION", "DEFER_EMPTY_RESOLVE", "EQAA", "EQAA_BLEND", "EQAA_DEPTH", "EQAA_SAMPLE",
            "FLOAT_ARRAY", "IMAGE_RETRY",
            "INLINE_COLOR", "LINES", "LIVERPOOL_RAW", "NULL_DEPTH", "NULL_IMAGES", "PIXEL_ARRAY",
            "PIXEL_BORDER", "PIXEL_REPEAT", "PRT_COLOR", "PS_BOUNDED_OPEN_ENDED", "PS_EMPTY",
            "PS_ROOT_ALIAS", "QUEUE_REFRESH", "RECYCLE_PIPELINES", "RECYCLE_VERTEX", "REUSE_PAIR_FRAGMENT",
            "RGB_POLYGON", "RG_ZERO_ALPHA", "SCENE_READS", "SINGLE_COLOR_SLICE", "SMALL_READS", "UI_CENTER",
            "TRACE", "VERTEX_CACHE", "VERTEX_EMPTY", "VERTEX_GUARDED", "VERTEX_MIP", "VERTEX_PAIRED", "VOLUME_ARCHIVE",
            "VOLUME_FILTER", "VOLUME_LIGHT", "VOLUME_SEED"};
        return std::ranges::find(enabled, suffix) != std::end(enabled) ||
               std::ranges::find(optional, suffix) != std::end(optional);
    }
};

inline id PeakFootprint() {
    rusage_info_v4 usage{};
    if (::proc_pid_rusage(::getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&usage)))
        return NSNull.null;
    return @(usage.ri_lifetime_max_phys_footprint);
}

// Recheck while inside the Metal compiler or a GPU wait, when the replay
// thread cannot service a stop request. No game or shared compiler is killed.
class Budget {
public:
    Budget() {
        Check();
        monitor = std::thread([this] {
            std::unique_lock lock(mutex);
            while (!stop.wait_for(lock, std::chrono::milliseconds(100), [this] { return done; })) {
                try { Check(); }
                catch (const std::exception& e) {
                    std::fprintf(stderr, "armGT Compare stopped. %s\n", e.what());
                    std::_Exit(4);
                }
            }
        });
    }
    ~Budget() {
        {
            std::scoped_lock lock(mutex);
            done = true;
        }
        stop.notify_all();
        monitor.join();
    }
    static void Check() {
        U64 available = 0;
        Require(!armgt_startup_free(&available) && available > 25'000'000'000ULL, "25 GB disk reserve reached");
        U64 total = 0;
        int other = 0;
        Require(!armgt_compilers(&total, &other), "Cannot check Metal compiler usage");
        int capacity = ::proc_listpids(PROC_UID_ONLY, ::getuid(), nullptr, 0);
        Require(capacity > 0 && capacity <= (1 << 20), "Cannot check armGT memory");
        std::vector<pid_t> pids(capacity / sizeof(pid_t) + 128);
        const auto size = pids.size() * sizeof(pid_t);
        const auto used = ::proc_listpids(PROC_UID_ONLY, ::getuid(), pids.data(), int(size));
        Require(used > 0 && std::size_t(used) < size, "Cannot check armGT memory");
        U64 self = 0;
        Require(!armgt_footprint(::getpid(), &self), "Cannot check replay memory");
        total += self;
        for (std::size_t i = 0; i < used / sizeof(pid_t); ++i) {
            const auto pid = pids[i];
            char name[128]{};
            if (pid <= 0 || pid == ::getpid() || ::proc_name(pid, name, sizeof(name)) <= 0) continue;
            if (!std::string_view(name).starts_with("armgt-")) continue;
            U64 bytes = 0;
            const auto err = armgt_footprint(pid, &bytes);
            Require(!err || err == ESRCH, "Cannot check armGT process memory");
            total += bytes;
        }
        Require(total < 11'000'000'000ULL, "11 GB combined armGT and Metal memory ceiling reached");
    }

private:
    std::mutex mutex;
    std::condition_variable stop;
    bool done = false;
    std::thread monitor;
};

} // namespace armgt::compare
