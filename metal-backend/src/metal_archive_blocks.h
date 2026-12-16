#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

namespace armgt::pipeline_catalog {

// Worker-only cache of verified immutable blocks. Each slot owns its load,
// so an unrelated disk read or Metal call never holds the directory lock.
// A waiter pins its slot until it has copied the result, including misses.
template<class Block, std::size_t Capacity, std::size_t Parallel = Capacity, std::size_t Budget = 0>
class ArchiveBlocks {
    static_assert(Parallel > 0 && Capacity >= Parallel);
    struct Slot {
        std::optional<std::size_t> number;
        std::uint64_t stamp = 0;
        std::size_t readers = 0, charge = 0;
        bool loading = false;
        Block value{};
    };

public:
    template<class Load>
    Block Get(std::size_t number, Load&& load) {
        static_assert(!Budget);
        return GetBudgeted(number, [] { return std::size_t{}; }, [&](std::size_t) { return load(); });
    }

    // Reserve the complete file length before loading, including concurrent
    // loaders. The loader must check this bound independently on its open fd.
    template<class Measure, class Load>
    Block GetBudgeted(std::size_t number, Measure&& measure, Load&& load) {
        std::optional<std::size_t> allowance;
        if constexpr (!Budget) allowance = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            Slot* choice = nullptr;
            for (auto& slot : entries_) {
                if (slot.number == number) {
                    if (slot.loading) {
                        ++slot.readers;
                        changed_.wait(lock, [&] { return !slot.loading; });
                        if (!--slot.readers) changed_.notify_all();
                    }
                    slot.stamp = ++clock_;
                    return slot.value;
                }
                if (!slot.loading && !slot.readers && (!choice || slot.stamp < choice->stamp))
                    choice = &slot;
            }
            if (!choice || opening_ == Parallel) {
                changed_.wait(lock);
                continue;
            }
            if constexpr (Budget) {
                if (!allowance) {
                    lock.unlock();
                    try {
                        allowance = measure();
                    } catch (...) {
                        return {};
                    }
                    if (*allowance > Budget) return {};
                    lock.lock();
                    continue; // A peer may have loaded this block meanwhile.
                }
                if (resident_ - choice->charge > Budget - *allowance) {
                    Slot* victim = nullptr;
                    for (auto& slot : entries_) {
                        if (slot.charge && !slot.loading && !slot.readers &&
                            (!victim || slot.stamp < victim->stamp)) victim = &slot;
                    }
                    if (!victim) {
                        changed_.wait(lock);
                        continue;
                    }
                    resident_ -= victim->charge;
                    Block displaced = std::move(victim->value);
                    *victim = {};
                    lock.unlock();
                    displaced = {};
                    lock.lock();
                    continue;
                }
                resident_ -= choice->charge;
                choice->charge = *allowance;
                resident_ += *allowance;
            }
            ++opening_;
            choice->number = number;
            choice->loading = true;
            Block previous = std::move(choice->value);
            lock.unlock();

            // Release a displaced archive outside the lock before opening a new one.
            previous = {};
            Block value{};
            try {
                value = load(*allowance);
            } catch (...) {
                // Treat a failed optional archive as a cache miss for all waiters.
            }
            lock.lock();
            --opening_;
            choice->value = value;
            choice->stamp = ++clock_;
            choice->loading = false;
            lock.unlock();
            changed_.notify_all();
            return value;
        }
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::array<Slot, Capacity> entries_{};
    std::uint64_t clock_ = 0;
    std::size_t opening_ = 0, resident_ = 0;
};

} // namespace armgt::pipeline_catalog
