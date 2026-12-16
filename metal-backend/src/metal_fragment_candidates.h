#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace armgt::metal {

// Large buckets can contain live, unbound and unsupported image descriptors
// with different masks. Each table lists candidates rejected by one nibble.
// Missing constraints are wildcards. Keeping only some constraints is safe
// because all surviving profiles still go through the full matcher.
class FragmentCandidates {
    static constexpr std::size_t kMaxColumns = 12;
    static constexpr std::size_t kMaxBlocks = 16;
    struct Column {
        std::uint32_t offset;
        unsigned shift;
    };
    std::array<Column, kMaxColumns> columns_{};
    std::size_t count_ = 0;
    std::size_t blocks_ = 0;
    std::vector<std::uint64_t> rejected_;
    std::vector<std::size_t> indices_;
    std::vector<std::size_t> candidates_;

public:
    template <typename GetWords>
    bool Build(std::span<const std::size_t> indices, std::size_t dword_count, GetWords words) {
        count_ = 0;
        if (indices.size() < 32 || indices.size() > kMaxBlocks * 64) return false;
        blocks_ = (indices.size() + 63) / 64;
        indices_.assign(indices.begin(), indices.end());
        candidates_.reserve(indices.size());
        rejected_.clear();
        for (std::size_t i = 0; i < indices.size(); ++i) {
            for (const auto& w : words(indices[i])) {
                if (w.offset >= dword_count) continue;
                for (auto mask = w.mask; mask;) {
                    const unsigned shift = std::countr_zero(mask) & ~3u;
                    const auto m = (mask >> shift) & 15u;
                    mask &= ~(15u << shift);
                    std::size_t j = 0;
                    while (j < count_ && (columns_[j].offset != w.offset || columns_[j].shift != shift)) ++j;
                    if (j == count_) {
                        if (count_ == kMaxColumns) continue;
                        columns_[count_++] = {w.offset, shift};
                        rejected_.resize(count_ * 16 * blocks_);
                    }
                    const auto value = (w.value >> shift) & m;
                    const auto bit = std::uint64_t{1} << (i % 64);
                    for (unsigned v = 0; v < 16; ++v) {
                        if ((v & m) != value) rejected_[(j * 16 + v) * blocks_ + i / 64] |= bit;
                    }
                }
            }
        }
        return count_ != 0;
    }

    std::vector<std::size_t>& Lookup(std::span<const std::uint32_t> flat) {
        std::array<std::uint64_t, kMaxBlocks> hits;
        std::fill_n(hits.begin(), blocks_, UINT64_MAX);
        if (indices_.size() % 64) hits[blocks_ - 1] = (std::uint64_t{1} << (indices_.size() % 64)) - 1;
        for (std::size_t j = 0; j < count_; ++j) {
            const auto [offset, shift] = columns_[j];
            if (offset >= flat.size()) continue;
            const auto v = (flat[offset] >> shift) & 15u;
            const auto* reject = rejected_.data() + (j * 16 + v) * blocks_;
            for (std::size_t b = 0; b < blocks_; ++b) hits[b] &= ~reject[b];
        }
        candidates_.clear();
        for (std::size_t b = 0; b < blocks_; ++b) {
            for (auto bits = hits[b]; bits; bits &= bits - 1) {
                candidates_.push_back(indices_[64 * b + std::countr_zero(bits)]);
            }
        }
        return candidates_;
    }
};

} // namespace armgt::metal
