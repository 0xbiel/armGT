#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace armgt::aot {
// stage_aot emits targets in PC order. One bit per guest byte, plus the
// index of each word's first set bit, lets us reuse the immutable Mach-O
// function table. Empty 64 KiB regions between modules cost one pointer.
template <class Target>
class TargetIndex {
    using Fn = decltype(Target::function);
    static constexpr uint32_t has_override = 1u << 31;
    struct Word {
        uint32_t bits = 0;
        uint32_t first = 0;
    };
    using Page = std::array<Word, 65536 / 32>;
    std::span<const Target> targets_;
    uint64_t base_ = 0;
    std::vector<std::unique_ptr<Page>> pages_;
    std::unordered_map<uint64_t, Fn> overrides_;

    Word* find_word(uint64_t pc) const {
        const auto page = (pc >> 16) - base_;
        if (page >= pages_.size() || !pages_[page]) return nullptr;
        return &(*pages_[page])[(pc & 65535) >> 5];
    }

    bool can_index() const {
        if (targets_.empty() || targets_.size() >= has_override) return false;
        // Avoid allocating a large directory or thousands of nearly empty
        // pages for nonstandard, sparse or unordered stage descriptors.
        const auto span = (targets_.back().pc >> 16) - (targets_.front().pc >> 16);
        if (span > (1u << 20) || span > 4096 + targets_.size() * 2) return false;
        size_t populated = 1;
        for (size_t i = 1; i < targets_.size(); ++i) {
            const auto pc = targets_[i].pc, previous = targets_[i - 1].pc;
            if (pc <= previous) return false;
            if ((pc >> 16) != (previous >> 16)) ++populated;
        }
        return populated <= 8 + targets_.size() / 512;
    }

public:
    explicit TargetIndex(std::span<const Target> targets) : targets_(targets) {
        if (!can_index()) {
            for (const auto& t : targets) overrides_.try_emplace(t.pc, t.function);
            return;
        }
        base_ = targets.front().pc >> 16;
        pages_.resize((targets.back().pc >> 16) - base_ + 1);
        for (uint32_t i = 0; i < targets.size(); ++i) {
            const auto pc = targets[i].pc;
            auto& page = pages_[(pc >> 16) - base_];
            if (!page) page = std::make_unique<Page>();
            auto& word = (*page)[(pc & 65535) >> 5];
            if (!word.bits) word.first = i;
            word.bits |= 1u << (pc & 31);
        }
    }

    Fn lookup(uint64_t pc) const {
        if (pages_.empty()) [[unlikely]] {
            auto it = overrides_.find(pc);
            return it == overrides_.end() ? nullptr : it->second;
        }
        auto* word = find_word(pc);
        const auto bit = 1u << (pc & 31);
        if (!word || !(word->bits & bit)) return nullptr;
        if (word->first & has_override) [[unlikely]] {
            auto it = overrides_.find(pc);
            if (it != overrides_.end()) return it->second;
        }
        const auto rank = std::popcount(word->bits & (bit - 1));
        return targets_[(word->first & ~has_override) + rank].function;
    }

    // Install runtime hooks before starting guest threads. Never mutate the
    // read-only function table or redirect other targets in the same word.
    Fn replace(uint64_t pc, Fn replacement) {
        const auto previous = lookup(pc);
        if (!previous) return nullptr;
        if (auto* word = find_word(pc)) word->first |= has_override;
        overrides_[pc] = replacement;
        return previous;
    }
};
} // namespace armgt::aot
