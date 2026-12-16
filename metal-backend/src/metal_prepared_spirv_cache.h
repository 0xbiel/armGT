#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace armgt::metal {

// Shared under the compiler's flight mutex. Evicting a result drops only
// the cache reference, so consumers can continue to compile from it.
class PreparedSpirvCache {
public:
    using Words = std::vector<std::uint32_t>;
    using Result = std::shared_ptr<const Words>;

    explicit PreparedSpirvCache(std::size_t byte_limit) : limit_(byte_limit / sizeof(std::uint32_t)) {}
    PreparedSpirvCache(const PreparedSpirvCache&) = delete;
    PreparedSpirvCache& operator=(const PreparedSpirvCache&) = delete;

    Result Find(std::uint64_t hash, std::span<const std::uint32_t> words) {
        const auto [first, end] = index_.equal_range(hash);
        for (auto it = first; it != end; ++it) {
            const auto entry = it->second;
            if (!std::ranges::equal(entry->input, words)) continue;
            entries_.splice(entries_.begin(), entries_, entry);
            return entry->output;
        }
        return {};
    }

    // Only the owner of the unique in-flight compilation inserts the result.
    void Insert(std::uint64_t hash, Words input, Result output) {
        const auto cost = input.capacity() + output->capacity();
        if (input.empty() || cost > limit_) return;
        while (used_ > limit_ - cost) {
            const auto oldest = std::prev(entries_.end());
            const auto [first, end] = index_.equal_range(oldest->hash);
            for (auto it = first; it != end; ++it) {
                if (it->second == oldest) {
                    index_.erase(it);
                    break;
                }
            }
            used_ -= oldest->input.capacity() + oldest->output->capacity();
            entries_.pop_back();
        }
        entries_.push_front({hash, std::move(input), std::move(output)});
        index_.emplace(hash, entries_.begin());
        used_ += cost;
    }

private:
    struct Entry {
        std::uint64_t hash;
        Words input;
        Result output;
    };
    std::list<Entry> entries_;
    std::unordered_multimap<std::uint64_t, std::list<Entry>::iterator> index_;
    std::size_t limit_;
    std::size_t used_ = 0;
};

} // namespace armgt::metal
