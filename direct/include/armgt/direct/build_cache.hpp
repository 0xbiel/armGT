#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace armgt::direct {

// One cache per device. Only compiler workers may enter Get. The first
// worker builds outside the lock, concurrent requests join its result, and
// a failed entry releases its capacity so it can be retried from fresh input.
template<class Key, class Value>
class BuildCache {
public:
    using Result = std::shared_ptr<const Value>;
    enum class Policy { Reject, RecycleIdle };
    enum class Lookup { Build, Hit, Join, Capacity };
    struct Stats {
        std::size_t builds{}, ready{}, hits{}, joins{}, failed{}, rejected{}, bytes{}, evicted{};
    };
    BuildCache(std::size_t count, std::size_t bytes, Policy policy = Policy::Reject)
        : count_(count), bytes_(bytes), policy_(policy) {}

    template<class Factory>
    Result Get(const Key& key, std::size_t charge, Factory&& build, Lookup* lookup = nullptr) {
        std::vector<std::shared_ptr<Entry>> retired;
        std::shared_ptr<Entry> entry;
        {
            std::unique_lock lock(mutex_);
            if (auto found = entries_.find(key); found != entries_.end()) {
                entry = found->second;
                if (entry->building) {
                    if (lookup) *lookup = Lookup::Join;
                    ++stats_.joins;
                    entry->done.wait(lock, [&] { return !entry->building; });
                } else {
                    if (lookup) *lookup = Lookup::Hit;
                    ++stats_.hits;
                }
                if (entry->value) entry->touched = ++clock_;
                return entry->value;
            }
            if (!Fits(charge) && !Recycle(charge, retired)) {
                if (lookup) *lookup = Lookup::Capacity;
                ++stats_.rejected;
                return {};
            }
            if (lookup) *lookup = Lookup::Build;
            entry = std::make_shared<Entry>();
            entry->charge = charge;
            entries_.emplace(key, entry);
            stats_.bytes += charge;
            ++stats_.builds;
        }

        // Releasing a Metal function may run driver code. Keep it out of
        // the lock and release it before allocating its replacement.
        retired.clear();
        Result value;
        try {
            value = std::forward<Factory>(build)();
        } catch (...) {
            // A failed worker must release every waiter even on exceptions.
        }
        {
            std::lock_guard lock(mutex_);
            entry->value = value;
            entry->building = false;
            if (value) {
                entry->touched = ++clock_;
                ++stats_.ready;
            } else {
                ++stats_.failed;
                stats_.bytes -= charge;
                entries_.erase(key);
            }
        }
        entry->done.notify_all();
        return value;
    }

    // Scheduling hints only. A worker still performs the authoritative
    // lookup and reservation in Get, including joins with concurrent builds.
    bool HasRoom(std::size_t charge) const {
        std::lock_guard lock(mutex_);
        return Fits(charge);
    }

    // A reader may see a full cache long before the worker gets the job.
    // Account for releasable results without evicting, touching or pinning
    // them here. Get rechecks eligibility under the same lock.
    bool CanAdmit(std::size_t charge) const {
        std::lock_guard lock(mutex_);
        if (Fits(charge)) return true;
        if (!MayRecycle(charge)) return false;
        auto available = bytes_ - stats_.bytes;
        for (const auto& pair : entries_) {
            if (!Idle(pair.second)) continue;
            available += pair.second->charge;
            if (available >= charge) return true;
        }
        return false;
    }

    bool Contains(const Key& key) const {
        std::lock_guard lock(mutex_);
        return entries_.contains(key);
    }

    // Pin an existing result without joining a build or changing recency.
    // The predicate runs under the cache lock and must only compare data.
    template<class Predicate>
    [[nodiscard]] Result PinReadyIf(Predicate matches) const {
        std::lock_guard lock(mutex_);
        for (const auto& [key, entry] : entries_) {
            if (entry->value && matches(key, *entry->value)) return entry->value;
        }
        return {};
    }

    Stats Snapshot() const {
        std::lock_guard lock(mutex_);
        return stats_;
    }

private:
    struct Entry {
        std::condition_variable done;
        bool building{true};
        std::size_t charge{};
        std::uint64_t touched{};
        Result value;
    };
    using Entries = std::map<Key, std::shared_ptr<Entry>>;

    bool Fits(std::size_t charge) const {
        return charge && entries_.size() < count_ && charge <= bytes_ - stats_.bytes;
    }

    bool MayRecycle(std::size_t charge) const {
        return policy_ == Policy::RecycleIdle && count_ && charge && charge <= bytes_;
    }

    static bool Idle(const std::shared_ptr<Entry>& entry) {
        // Waiters hold the entry until they obtain the result. External
        // users hold the result itself.
        return !entry->building && entry.use_count() == 1 && entry->value.use_count() == 1;
    }

    bool Recycle(std::size_t charge, std::vector<std::shared_ptr<Entry>>& retired) {
        if (!MayRecycle(charge)) return false;
        using Iterator = typename Entries::iterator;
        std::vector<Iterator> idle;
        std::size_t available = bytes_ - stats_.bytes;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const auto& entry = it->second;
            if (!Idle(entry)) continue;
            idle.push_back(it);
            available += entry->charge;
        }
        // Do not discard a single valid entry for an impossible reservation.
        if (idle.empty() || available < charge) return false;
        std::sort(idle.begin(), idle.end(), [](Iterator a, Iterator b) {
            return a->second->touched < b->second->touched;
        });
        retired.reserve(idle.size());
        for (auto it : idle) {
            stats_.bytes -= it->second->charge;
            --stats_.ready;
            ++stats_.evicted;
            retired.push_back(std::move(it->second));
            entries_.erase(it);
            if (Fits(charge)) break;
        }
        return true;
    }

    const std::size_t count_, bytes_;
    const Policy policy_;
    std::uint64_t clock_{};
    mutable std::mutex mutex_;
    Entries entries_;
    Stats stats_;
};

} // namespace armgt::direct
