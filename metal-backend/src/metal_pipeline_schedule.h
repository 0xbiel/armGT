#pragma once

#include "metal_compile_demand.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace armgt::metal {

// A repeatedly requested material can wait arbitrarily long if every refresh
// moves it to the end of the descriptor queue. Use original age for fairness
// only among fresh snapshots. The caller still expires old guest descriptors.
template<class Jobs>
auto PickShaderRead(Jobs& queue, unsigned& pops, RecentDraws::Clock::time_point now,
                    RecentDraws::Clock::duration lifetime, bool fair) {
    auto chosen = std::prev(queue.end());
    if (++pops % 4 == 0 || queue.size() == 1) return chosen;
    const bool overdue = fair && pops % 4 == 2;
    auto oldest = queue.end();
    unsigned best = 0;
    for (auto it = queue.end(); it != queue.begin();) {
        --it;
        if (now - it->enqueued_at > lifetime / 2) break;
        if (overdue && now - it->demand->submitted >= lifetime &&
            (oldest == queue.end() || it->demand->submitted < oldest->demand->submitted)) {
            oldest = it;
        }
        const auto score = it->demand->Score(now);
        if (score > best) {
            chosen = it;
            best = score;
        }
    }
    return oldest == queue.end() ? chosen : oldest;
}

// Advisory membership only. Two cheap probes over the immutable stage
// lengths avoid unpacking modules, recomputing both digests or touching
// disk under the work queue lock. A collision changes only job order.
class ArchiveShapes {
public:
    void Add(std::size_t vertex, std::size_t fragment, bool flip) noexcept {
        const auto h = Mix(vertex, fragment, flip);
        for (auto i : {h >> 15, h & 0x1ffffu}) bits_[i / 64] |= std::uint64_t{1} << (i % 64);
    }
    bool Matches(std::size_t vertex, std::size_t fragment, bool flip) const noexcept {
        const auto h = Mix(vertex, fragment, flip);
        for (auto i : {h >> 15, h & 0x1ffffu})
            if (!(bits_[i / 64] & (std::uint64_t{1} << (i % 64)))) return false;
        return true;
    }

private:
    static std::uint32_t Mix(std::size_t vertex, std::size_t fragment, bool flip) noexcept {
        return std::uint32_t(vertex) * 0x9e3779b1u ^ std::uint32_t(fragment) * 0x85ebca77u ^
               (flip ? 0xc2b2ae3du : 0u);
    }
    std::array<std::uint64_t, 2048> bits_{};
};

// A hint can change only the order of jobs. Never reuse a function, layout,
// binding or PSO based on a hash. Ready predictions may be stale after cache
// eviction, so an ordinary worker must always be able to complete any job.
class RasterSchedule {
public:
    using Clock = RecentDraws::Clock;
    enum Cost : unsigned { Unknown, Small, Recorded, Recent, CatalogCandidate, CatalogMatch };

    void Prepared(std::size_t hash) noexcept {
        if (hash) recent_[hash % kSlots].store(hash, std::memory_order_relaxed);
    }

    void RecordedStage(std::size_t hash) noexcept {
        if (hash) disk_[hash % kSlots].store(hash, std::memory_order_relaxed);
    }

    Cost Estimate(std::size_t hash, std::size_t words) const noexcept {
        if (!words || (hash && recent_[hash % kSlots].load(std::memory_order_relaxed) == hash))
            return Recent;
        if (hash && disk_[hash % kSlots].load(std::memory_order_relaxed) == hash) return Recorded;
        return words <= 4096 ? Small : Unknown;
    }

    // Only access the active list under the raster queue lock. A hot variant
    // that would just wait on an identical in-flight library can run later.
    void Start(std::size_t hash) noexcept {
        if (hash && active_count_ < active_.size()) active_[active_count_++] = hash;
    }

    void Finish(std::size_t hash, bool success) noexcept {
        if (!hash) return;
        if (success) Prepared(hash);
        for (unsigned i = 0; i < active_count_; ++i) {
            if (active_[i] == hash) {
                active_[i] = active_[--active_count_];
                return;
            }
        }
    }

    template<class Job>
    Cost Classify(const Job& job, const ArchiveShapes* shapes) const noexcept {
        if (shapes && job.guest_bindings &&
            shapes->Matches(job.vertex_spirv.size(), job.fragment_spirv.size(), job.flip_vertex_y))
            return CatalogCandidate;
        return Estimate(job.fragment_spirv.Hash(), job.fragment_spirv.size());
    }

    template<class Jobs>
    auto Pick(Jobs& queue, unsigned& pops, Clock::time_point now) const {
        return Select(queue, pops, now, [this](const auto& job, unsigned turn, std::uint64_t demand) {
            const auto cost = Estimate(job.fragment_spirv.Hash(), job.fragment_spirv.size());
            return turn == 2
                ? (std::uint64_t(demand != 0) << 40) + (std::uint64_t(cost) << 32) + demand
                : (demand << 2) + cost;
        });
    }

    template<class Jobs>
    auto PickPrepared(Jobs& queue, unsigned& pops, Clock::time_point now, const ArchiveShapes* shapes) const {
        return Select(queue, pops, now, [&](const auto& job, unsigned turn, std::uint64_t demand) {
            // An archive candidate may have been requested just once. Give it
            // the next non-FIFO slot. Two turns also favor already-built
            // fragment variants. The other goes to the highest live demand.
            const auto cost = Classify(job, shapes);
            const unsigned rank = cost == CatalogCandidate ? 2u : unsigned(turn <= 2 && cost == Recent);
            return (std::uint64_t(rank) << 32) + demand;
        });
    }

    // One worker can drain known recipes even while source compilers are
    // occupied. A stale entry follows the ordinary build and retry path.
    template<class Jobs>
    auto PickCatalog(Jobs& queue, Clock::time_point now) const {
        auto chosen = queue.end();
        unsigned best = 0;
        for (auto it = queue.begin(); it != queue.end(); ++it) {
            if (!it->catalog_match) continue;
            const auto score = it->demand->Score(now);
            if (chosen == queue.end() || score > best) {
                chosen = it;
                best = score;
            }
        }
        return chosen;
    }

    template<class Jobs>
    auto PickLive(Jobs& queue, unsigned& pops, Clock::time_point now) const {
        return Select(queue, pops, now, [&](const auto& job, unsigned turn, std::uint64_t demand) {
            // Keep two turns for live work and one for the oldest job.
            // A word-count coincidence no longer outranks visible geometry.
            const auto recent = Estimate(job.fragment_spirv.Hash(), job.fragment_spirv.size()) == Recent;
            const unsigned bonus = turn == 1 ? (job.catalog_match ? 2u : unsigned(recent)) :
                                   unsigned(turn == 2 && demand && (job.catalog_match || recent));
            return (std::uint64_t(bonus) << 32) + demand;
        });
    }

private:
    template<class Jobs, class Rank>
    auto Select(Jobs& queue, unsigned& pops, Clock::time_point now, Rank rank) const {
        auto chosen = queue.begin();
        const unsigned turn = ++pops % 4;
        if (!turn || queue.size() == 1) return chosen;
        std::uint64_t best = 0;
        for (auto it = queue.begin(); it != queue.end(); ++it) {
            const auto hash = it->fragment_spirv.Hash();
            if (hash && Active(hash)) continue;
            const auto value = rank(*it, turn, it->demand->Score(now));
            if (value + 1 > best) {
                chosen = it;
                best = value + 1;
            }
        }
        return chosen;
    }

    bool Active(std::size_t hash) const noexcept {
        for (unsigned i = 0; i < active_count_; ++i)
            if (active_[i] == hash) return true;
        return false;
    }
    static constexpr std::size_t kSlots = 2048;
    std::array<std::atomic_size_t, kSlots> recent_{}, disk_{};
    std::array<std::size_t, 24> active_{};
    unsigned active_count_ = 0;
};

} // namespace armgt::metal
