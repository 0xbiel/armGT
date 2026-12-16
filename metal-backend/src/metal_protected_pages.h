#pragma once

#include "armgt/metal_guest_texture.hpp"
#include "armgt/protocol.hpp"

#include <array>
#include <bitset>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace armgt::metal {

// Protection changes often cover thousands of consecutive 16 KiB pages.
// Keep a bitmap per populated GiB so these runs need no per-page allocations.
class ProtectedPages {
    static constexpr std::uint64_t kBlockBytes = 1ull << 30;
    static constexpr std::uint64_t kPages = kBlockBytes / kPs4PageSize;
    using Block = std::bitset<kPages>;

public:
    [[nodiscard]] bool empty() const noexcept { return !count_ && other_.empty(); }

    [[nodiscard]] bool contains(std::uint64_t address) const {
        if (!InBitmap(address)) return other_.contains(address);
        const auto& block = blocks_[address / kBlockBytes];
        return block && (*block)[Index(address)];
    }

    void insert(std::uint64_t address) {
        if (!InBitmap(address)) {
            other_.insert(address);
            return;
        }
        auto& block = blocks_[address / kBlockBytes];
        if (!block) block = std::make_unique<Block>();
        auto bit = (*block)[Index(address)];
        if (!bit) {
            bit = true;
            ++count_;
        }
    }

    bool erase(std::uint64_t address) {
        if (!InBitmap(address)) return other_.erase(address) != 0;
        auto& block = blocks_[address / kBlockBytes];
        if (!block || !(*block)[Index(address)]) return false;
        (*block)[Index(address)] = false;
        --count_;
        return true;
    }

private:
    static constexpr bool InBitmap(std::uint64_t address) noexcept {
        return address < kLiverpoolGpuAddressLimit && !(address & kPs4PageMask);
    }
    static constexpr std::size_t Index(std::uint64_t address) noexcept {
        return (address % kBlockBytes) / kPs4PageSize;
    }

    std::array<std::unique_ptr<Block>, kLiverpoolGpuAddressLimit / kBlockBytes> blocks_{};
    std::size_t count_ = 0;
    // Guest VM callbacks may name addresses outside the GPU descriptor space.
    std::unordered_set<std::uint64_t> other_;
};

// GPU writeback needs to check the other page owners before restoring CPU
// access. Keep membership in the same sparse bitmap as GPU protection and
// visit the per-page metadata only when changing the watch itself.
template <typename Value>
class WatchedPages {
    using Map = std::unordered_map<std::uint64_t, Value>;
    using Iterator = typename Map::iterator;

public:
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool contains(std::uint64_t page) const { return pages_.contains(page); }
    Iterator begin() { return entries_.begin(); }
    Iterator end() { return entries_.end(); }
    Iterator find(std::uint64_t page) { return entries_.find(page); }

    Value& operator[](std::uint64_t page) {
        auto [it, inserted] = entries_.try_emplace(page);
        if (inserted) pages_.insert(page);
        return it->second;
    }

    Iterator erase(Iterator it) {
        pages_.erase(it->first);
        return entries_.erase(it);
    }

    bool erase(std::uint64_t page) {
        if (!pages_.erase(page)) return false;
        entries_.erase(page);
        return true;
    }

    bool erase_range(std::uint64_t first, std::uint64_t last) {
        const auto old_size = size();
        for (auto it = begin(); it != end();) {
            if (it->first >= first && it->first <= last) it = erase(it);
            else ++it;
        }
        return size() != old_size;
    }

    void clear() {
        pages_ = {};
        entries_.clear();
    }

private:
    ProtectedPages pages_;
    Map entries_;
};

} // namespace armgt::metal
