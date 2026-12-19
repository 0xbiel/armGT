#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <list>
#include <utility>
#include <vector>

namespace armgt::metal {

// An image bound earlier in a dispatch can be evicted while another
// output is being published. If it is published again, revoke every pool
// entry for that allocation, even one whose old GPU fence has not retired.
// A pooled copy must never outlive a new owner of the same allocation.
template <class Texture, class Waiting>
void WithdrawPooledTexture(const Texture& texture, std::size_t allocation,
                           std::vector<Texture>& available, std::vector<Waiting>& pending,
                           std::size_t& bytes) {
    auto retire = [&](const auto& candidate) {
        if (candidate != texture) return false;
        assert(bytes >= allocation);
        bytes -= std::min(bytes, allocation);
        return true;
    };
    std::erase_if(available, retire);
    std::erase_if(pending, [&](const auto& entry) { return retire(entry.tex); });
}

// Keep stable nodes in publication order for eviction, partial readback and
// reader tracking. Indexed bounds and allocation size stay fixed until erase.
// The compact index is sorted by start address. Its running maximum of ends
// also finds earlier, larger textures containing a requested mip or layer.
template <typename Texture>
class RetainedTextures {
    using List = std::list<Texture>;
    using Iterator = typename List::iterator;
    struct Hit {
        Iterator position;
        std::uint64_t order = 0;
    };
    struct Range {
        std::uint64_t first;
        std::uint64_t prefix_end;
        Hit hit;
    };

public:
    RetainedTextures() = default;
    RetainedTextures(const RetainedTextures&) = delete;
    RetainedTextures& operator=(const RetainedTextures&) = delete;

    auto begin() noexcept { return entries_.begin(); }
    auto end() noexcept { return entries_.end(); }
    auto begin() const noexcept { return entries_.begin(); }
    auto end() const noexcept { return entries_.end(); }
    bool empty() const noexcept { return entries_.empty(); }
    std::size_t size() const noexcept { return entries_.size(); }
    std::size_t Bytes() const noexcept { return bytes_; }
    std::uint64_t Version() const noexcept { return version_; }
    void BumpVersion() noexcept { ++version_; }

    void clear() {
        readbacks_.clear();
        ranges_.clear();
        entries_.clear();
        bytes_ = 0;
        ++version_;
    }

    Texture& Insert(Texture texture) {
        assert(texture.min_addr < texture.max_addr);
        const auto start = texture.min_addr;
        const auto i = std::ranges::upper_bound(ranges_, start, {}, &Range::first) - ranges_.begin();
        if (ranges_.size() == ranges_.capacity()) ranges_.reserve(2 * ranges_.size() + 8);
        if (texture.cpu_readback && readbacks_.size() == readbacks_.capacity())
            readbacks_.reserve(2 * readbacks_.size() + 4);
        const auto it = entries_.insert(entries_.end(), std::move(texture));
        if (it->cpu_readback) readbacks_.push_back(it);
        ranges_.insert(ranges_.begin() + i, Range{start, 0, {it, ++order_}});
        Repair(i);
        bytes_ += it->allocated_bytes;
        ++version_;
        return *it;
    }

    // Eligibility is decided on insertion and may be revoked after a failed
    // readback. Dirtiness, on the other hand, can change in either direction.
    bool HasPendingReadbacks() const noexcept {
        return std::ranges::any_of(readbacks_, [](Iterator it) {
            return it->cpu_readback && it->dirty_levels;
        });
    }

    Iterator erase(Iterator entry) {
        Unindex(entry);
        ++version_;
        return entries_.erase(entry);
    }

    template <typename Predicate>
    std::size_t EraseIf(Predicate&& predicate) {
        const auto old_size = size();
        for (auto it = begin(); it != end();) {
            if (predicate(*it)) it = erase(it);
            else ++it;
        }
        return old_size - size();
    }

    Texture Extract(Iterator it) {
        Unindex(it);
        Texture victim = std::move(*it);
        entries_.erase(it);
        ++version_;
        return victim;
    }

    Texture TakeOldest() { return Extract(begin()); }

    bool Overlaps(std::uint64_t address, std::uint64_t size) const noexcept {
        if (!size || ranges_.empty() || ranges_.back().prefix_end <= address) return false;
        const auto it = First(address);
        return it->first <= address || it->first - address < size;
    }

    // Snapshot the matching iterators before visiting. Erasing one texture
    // must not invalidate another hit. Most requests touch a single entry.
    class Matches {
        friend class RetainedTextures;
        std::array<Hit, 4> local_;
        std::vector<Hit> spill_;
        std::size_t size_ = 0;

        void Add(Hit hit) {
            if (size_ < local_.size()) local_[size_] = hit;
            else {
                if (spill_.empty()) spill_.assign(local_.begin(), local_.end());
                spill_.push_back(hit);
            }
            ++size_;
        }
    public:
        auto begin() noexcept { return spill_.empty() ? local_.data() : spill_.data(); }
        auto end() noexcept { return begin() + size_; }
    };

    Matches Lookup(std::uint64_t address, std::uint64_t size, bool newest_first = false) {
        Matches matches;
        if (!size) return matches;
        for (auto it = First(address); it != ranges_.end(); ++it) {
            if (it->first > address && it->first - address >= size) break;
            if (it->hit.position->max_addr > address) matches.Add(it->hit);
        }
        if (matches.size_ > 1) {
            std::ranges::sort(matches, [newest_first](const Hit& a, const Hit& b) {
                return newest_first ? a.order > b.order : a.order < b.order;
            });
        }
        return matches;
    }

    // Describing a split atlas needs ownership cardinality, not publication
    // order. Stop at the second matching bound; do not allocate a hit list.
    template <typename Predicate>
    bool FindUnique(std::uint64_t address, std::uint64_t size, Texture*& owner, Predicate&& predicate,
                    std::uint64_t* publication = nullptr) {
        owner = nullptr;
        if (publication) *publication = 0;
        if (!size) return true;
        for (auto it = First(address); it != ranges_.end(); ++it) {
            if (it->first > address && it->first - address >= size) break;
            auto& e = *it->hit.position;
            if (e.max_addr <= address || !predicate(e)) continue;
            if (owner) {
                owner = nullptr;
                if (publication) *publication = 0;
                return false;
            }
            owner = &e;
            if (publication) *publication = it->hit.order;
        }
        return true;
    }

    template <typename Predicate>
    bool Any(std::uint64_t address, std::uint64_t size, Predicate&& predicate) const {
        if (!size) return false;
        for (auto it = First(address); it != ranges_.end(); ++it) {
            if (it->first > address && it->first - address >= size) break;
            const auto& entry = *it->hit.position;
            if (entry.max_addr > address && predicate(entry)) return true;
        }
        return false;
    }

private:
    void Unindex(Iterator entry) {
        auto slot = std::ranges::lower_bound(ranges_, entry->min_addr, {}, &Range::first);
        while (slot != ranges_.end() && slot->hit.position != entry) ++slot;
        assert(slot != ranges_.end());
        const auto index = slot - ranges_.begin();
        ranges_.erase(slot);
        Repair(index);
        if (!readbacks_.empty()) std::erase(readbacks_, entry);
        bytes_ -= entry->allocated_bytes;
    }

    auto First(std::uint64_t address) const noexcept {
        return std::ranges::upper_bound(ranges_, address, {}, &Range::prefix_end);
    }

    void Repair(std::size_t i) noexcept {
        auto high = i ? ranges_[i - 1].prefix_end : 0;
        for (; i < ranges_.size(); ++i) {
            auto& item = ranges_[i];
            high = std::max(high, item.hit.position->max_addr);
            if (item.prefix_end == high) break;
            item.prefix_end = high;
        }
    }

    List entries_;
    std::vector<Range> ranges_;
    std::vector<Iterator> readbacks_;
    std::uint64_t order_ = 0;
    std::uint64_t version_ = 1;
    std::size_t bytes_ = 0;
};

} // namespace armgt::metal
