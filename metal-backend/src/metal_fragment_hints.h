#pragma once

#include "armgt/metal_backend.hpp"
#include "armgt/metal_msl_source.hpp"

#include <array>
#include <cstdlib>
#include <functional>
#include <optional>
#include <span>
#include <string>

namespace armgt {

std::optional<MetalMslSource> PrepareGuestFragmentHint(std::span<const std::uint32_t> words, std::string& error);

namespace metal {

// An optional lookahead holds only immutable SPIR-V allocations. The eligibility
// callback lives on the owning warm worker's stack and expires before publication.
struct FragmentHints {
    static constexpr unsigned Capacity = 4;
    static constexpr unsigned Backlog = 24;
    static unsigned Limit() noexcept {
        static const unsigned limit = [] {
            const char* value = std::getenv("ARMGT_METAL_FRAGMENT_BATCH");
            return value && value[0] >= '2' && value[0] <= '4' && !value[1]
                ? static_cast<unsigned>(value[0] - '0') : 0u;
        }();
        return limit;
    }
    static bool Large(const MetalShaderWords& words) noexcept {
        return words.size() >= 4096 && words.size() <= 65536;
    }
    void Offer(const MetalShaderWords& words, std::size_t owner_hash) noexcept {
        if (count >= stages.size() || !Large(words) || words.Hash() == owner_hash) return;
        // A collision only drops a hint. The compiler and cache still identify
        // each member by its translated source and entry point.
        for (unsigned i = 0; i < count; ++i) {
            if (words.Hash() == stages[i].Hash()) return;
        }
        stages[count++] = words;
    }
    bool Active() const { return count && eligible && eligible(); }
    std::array<MetalShaderWords, Capacity - 1> stages{};
    unsigned count{};
    std::function<bool()> eligible;
};

// WarmPrograms can translate and compile several stages. Only a recognized
// fragment can consume the lookahead, and a nested scope restores its caller.
class FragmentHintScope {
public:
    explicit FragmentHintScope(const FragmentHints& hints) noexcept : old_(active_) {
        active_ = hints.count ? &hints : nullptr;
    }
    ~FragmentHintScope() { active_ = old_; }
    FragmentHintScope(const FragmentHintScope&) = delete;
    static const FragmentHints* Consume() noexcept {
        const auto* result = active_;
        active_ = nullptr;
        return result;
    }
    static bool Available() noexcept { return active_ != nullptr; }
private:
    static inline thread_local const FragmentHints* active_{};
    const FragmentHints* old_;
};

} // namespace metal
} // namespace armgt
