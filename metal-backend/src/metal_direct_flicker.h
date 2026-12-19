#pragma once

#include "armgt/metal_graphics_pm4.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace armgt::metal::flicker {

// Diagnostics only (ARMGT_DIRECT_FLICKER=1). A draw that is encoded in some
// frames and dropped in others shows as blinking (the Subaru emblem and car
// reflections, R494-R500). Per perf window, report each draw identity with
// both outcomes and the reasons it was dropped. No guest addresses are kept.
inline bool Enabled() {
    static const bool on = [] {
        const auto* v = std::getenv("ARMGT_DIRECT_FLICKER");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// The last image-binding rejection on this thread, set where it is decided.
inline thread_local const char* last_reason = nullptr;
// A detailed image rejection consumed by the next decline on this thread.
inline thread_local const char* detail = nullptr;

// Stable storage for formatted reasons (bounded; diagnostics only).
inline const char* Intern(const std::string& text) {
    static std::mutex m;
    static std::set<std::string> strings;
    std::lock_guard lock(m);
    if (strings.size() >= 4096 && !strings.contains(text)) return "overflow";
    return strings.insert(text).first->c_str();
}

using Key = std::array<std::uint32_t, 6>;
struct Entry {
    std::uint64_t encoded{}, dropped{};
    struct Reason { unsigned site{}; std::string_view label; std::uint64_t count{}; };
    std::array<Reason, 4> reasons{};
};

inline std::mutex& Mutex() { static std::mutex m; return m; }
inline std::map<Key, Entry>& Table() { static std::map<Key, Entry> t; return t; }

inline Key KeyOf(const MetalGraphicsState& s) {
    return {s.Program(MetalGuestGraphicsStage::Vs).Resources1(), s.Program(MetalGuestGraphicsStage::Ps).Resources1(),
            s.Program(MetalGuestGraphicsStage::Ps).Resources2(), s.color.info, s.color.extent, s.primitive};
}

inline void Encoded(const MetalGraphicsState& s, std::uint64_t n) {
    if (!Enabled() || !n) return;
    std::lock_guard lock(Mutex());
    auto& t = Table();
    if (t.size() >= 8192 && !t.contains(KeyOf(s))) return;
    t[KeyOf(s)].encoded += n;
}

// reason must be a string with static storage duration.
inline void Dropped(const MetalGraphicsState& s, std::uint64_t n, unsigned site, std::string_view reason) {
    if (!Enabled() || !n) return;
    std::lock_guard lock(Mutex());
    auto& t = Table();
    if (t.size() >= 8192 && !t.contains(KeyOf(s))) return;
    auto& e = t[KeyOf(s)];
    e.dropped += n;
    if (reason.empty()) reason = "other";
    for (auto& r : e.reasons) {
        if (!r.count) r = {site, reason, 0};
        if (r.site == site && r.label == reason) { r.count += n; return; }
    }
}

inline void Report() {
    if (!Enabled()) return;
    std::vector<std::pair<Key, Entry>> rows;
    {
        std::lock_guard lock(Mutex());
        for (const auto& [k, e] : Table())
            if (e.encoded && e.dropped) rows.emplace_back(k, e);
        Table().clear();
    }
    std::ranges::sort(rows, [](const auto& a, const auto& b) { return a.second.dropped > b.second.dropped; });
    if (rows.size() > 16) rows.resize(16);
    for (const auto& [k, e] : rows) {
        std::fprintf(stderr, "[armgt-direct-flicker] vs=%x ps=%x/%x cb=%x size=%ux%u prim=%u encoded=%llu dropped=%llu",
                     k[0], k[1], k[2], k[3], k[4] & 65535u, k[4] >> 16, k[5],
                     static_cast<unsigned long long>(e.encoded), static_cast<unsigned long long>(e.dropped));
        for (const auto& r : e.reasons)
            if (r.count)
                std::fprintf(stderr, " %u:%.*s=%llu", r.site, static_cast<int>(r.label.size()), r.label.data(),
                             static_cast<unsigned long long>(r.count));
        std::fputc('\n', stderr);
    }
}

} // namespace armgt::metal::flicker
