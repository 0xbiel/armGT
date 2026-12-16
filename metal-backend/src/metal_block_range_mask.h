#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace armgt::metal {

// A set bit means the range may overlap a write. Only a miss can rule one out.
// The bits repeat after WordCount * 64 blocks, including across address wrap
// in the bitmap. Guest addresses themselves saturate at the last byte.
template <unsigned BlockShift, std::size_t WordCount>
class BlockRangeMask {
    static_assert(BlockShift < 64 && std::has_single_bit(WordCount));
    static constexpr auto kBits = WordCount * 64ull;

    static std::uint64_t Last(std::uint64_t address, std::uint64_t size) noexcept {
        return address + std::min(size - 1, UINT64_MAX - address);
    }

    std::uint64_t min_addr_ = UINT64_MAX;
    std::uint64_t max_addr_ = 0;
    std::array<std::uint64_t, WordCount> bits_{};

public:
    void Clear() noexcept {
        min_addr_ = UINT64_MAX;
        max_addr_ = 0;
        bits_.fill(0);
    }

    void Add(std::uint64_t address, std::uint64_t size) noexcept {
        if (!size) return;
        const auto end = Last(address, size);
        min_addr_ = std::min(min_addr_, address);
        max_addr_ = std::max(max_addr_, end);
        const auto first = address >> BlockShift;
        const auto last = end >> BlockShift;
        if (last - first >= kBits - 1) {
            bits_.fill(UINT64_MAX);
            return;
        }
        const auto first_word = first / 64;
        const auto last_word = last / 64;
        const auto low = UINT64_MAX << (first % 64);
        const auto high = UINT64_MAX >> (63 - last % 64);
        if (first_word == last_word) {
            bits_[first_word % WordCount] |= low & high;
            return;
        }
        bits_[first_word % WordCount] |= low;
        for (auto word = first_word + 1; word < last_word; ++word) {
            bits_[word % WordCount] = UINT64_MAX;
        }
        bits_[last_word % WordCount] |= high;
    }

    bool MayOverlap(std::uint64_t address, std::uint64_t size) const noexcept {
        if (!size || address > max_addr_ || min_addr_ > max_addr_) return false;
        const auto end = Last(address, size);
        if (end < min_addr_) return false;
        const auto first = std::max(address, min_addr_) >> BlockShift;
        const auto last = std::min(end, max_addr_) >> BlockShift;
        const auto first_word = first / 64;
        const auto last_word = last / 64;
        const auto low = UINT64_MAX << (first % 64);
        const auto high = UINT64_MAX >> (63 - last % 64);
        const auto head = bits_[first_word % WordCount] & low;
        if (first_word == last_word) return (head & high) != 0;
        if (head || (bits_[last_word % WordCount] & high)) return true;
        if (last - first >= kBits - 1) return true;
        for (auto word = first_word + 1; word < last_word; ++word) {
            if (bits_[word % WordCount]) return true;
        }
        return false;
    }
};

// Short-lived pending writes only need a small filter. The renderer-wide
// history sees several GiB of addresses and needs a longer repeat distance.
using PendingWriteMask = BlockRangeMask<15, 512>;
using GpuWriteHistory = BlockRangeMask<14, 16384>;

} // namespace armgt::metal
