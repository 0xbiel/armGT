#pragma once

#include "metal_compile_demand.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace armgt::metal {

// Render thread only. A rejection stores demand, never a job, guest pointer,
// prewarm claim or shader owner. Nothing in this table is read by workers.
template<class Key, class Hash>
class RasterPsoAdmission {
    using Time = RecentDraws::Clock::time_point;
    struct Entry {
        explicit Entry(const Key& k) : key(k) {}
        Key key;
        RecentDraws traffic;
    };
    using Cell = std::optional<Entry>;
    std::array<std::array<Cell, 2>, 128> buckets{};
    Time prefer_until{}, history_until{};

    // Two probes. An eviction only loses a scheduling hint.
    Cell& Probe(const Key& key, Time now) {
        auto& pair = buckets[Hash{}(key) % buckets.size()];
        for (auto& slot : pair) {
            if (slot && slot->key == key) return slot;
        }
        if (!pair[0]) return pair[0];
        if (!pair[1]) return pair[1];
        return pair[0]->traffic.Score(now) < pair[1]->traffic.Score(now) ? pair[0] : pair[1];
    }

public:
    const bool apply;
    struct Stats {
        std::uint64_t full_draws = 0, repeated_batches = 0, evictions = 0;
        std::uint64_t cold_prepasses = 0, retries = 0, prepass_retries = 0, retry_weight = 0;
    };
    explicit RasterPsoAdmission(bool enabled) : apply(enabled) {}
    Stats TakeStats() { return std::exchange(stats, Stats{}); }

    void Blocked(const Key& key, Time now, std::size_t skipped) {
        if (!skipped) return;
        stats.full_draws += skipped;
        auto& slot = Probe(key, now);
        const bool fresh = slot && slot->traffic.Score(now);
        if (!slot || slot->key != key) {
            stats.evictions += fresh;
            slot.emplace(key);
        } else {
            stats.repeated_batches += fresh;
        }
        auto& demand = slot->traffic;
        demand.Record(now, static_cast<unsigned>(std::min<std::size_t>(skipped, 65535)));
        history_until = now + RecentDraws::kWindow;
        if (demand.Score(now) >= 2) prefer_until = history_until;
    }

    // Only on a zero-draw prescan with exactly one queue slot left. A
    // real draw always gets a free slot, even if it has no prior demand.
    bool YieldPrepass(const Key& key, Time now) {
        if (now >= prefer_until) return false;
        const auto& slot = Probe(key, now);
        if (slot && slot->key == key && slot->traffic.Score(now) >= 2) return false;
        ++stats.cold_prepasses;
        return apply;
    }

    // After the ordinary prewarm claim, before publishing a job. Preserve
    // timestamps and the decay phase. A prescan must not refresh old misses.
    void Admit(const Key& key, Time now, RecentDraws& waiting, bool prepass) {
        if (now > history_until) return;
        auto& slot = Probe(key, now);
        if (!slot || slot->key != key) return;
        const auto& old = slot->traffic;
        if (const auto score = old.Score(now)) {
            ++stats.retries;
            stats.prepass_retries += prepass;
            stats.retry_weight += score;
            if (score >= 2) prefer_until = {};
            if (apply) {
                waiting.weight.store(old.weight.load(std::memory_order_relaxed), std::memory_order_relaxed);
                waiting.latest.store(old.latest.load(std::memory_order_relaxed), std::memory_order_relaxed);
                waiting.decay_at = old.decay_at;
            }
        }
        slot.reset();
    }

private:
    Stats stats;
};

} // namespace armgt::metal
