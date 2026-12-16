#pragma once

#include "metal_fragment_alias.h"

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace armgt::metal {

// Live demand never takes the speculative compiler's disk lock. Borrow the
// immutable catalog if it already exists. Manual sessions with learning and
// no forecasting load a private snapshot on the first asynchronous request.
template<class Recipe, class Hash, class Blocks>
class LiveCatalog {
public:
    using Entries = std::vector<Recipe>;
    using Index = std::unordered_map<Recipe, std::size_t, Hash>;
    using Archive = decltype(std::declval<Blocks&>().Lookup(std::size_t{}));

    LiveCatalog(const char* option, std::string_view mode, const Entries& known, const Index& index)
        : enabled_(option && std::string_view(option) == "1" && mode != "record"),
          known_(known), index_(index) {}

    // Never start I/O or wait for initial publication on the renderer.
    // The index and block owner are immutable after the release store.
    bool Published() const noexcept {
        return published_.load(std::memory_order_acquire) != nullptr;
    }

    bool Contains(const Recipe& recipe) const noexcept {
        const auto* index = published_.load(std::memory_order_acquire);
        if (!index) return false;
        try {
            return index->contains(recipe);
        } catch (...) {
            return false;
        }
    }

    // For the existing preparation worker only. All workers join before
    // destruction. Neither Contains nor Published exposes an archive.
    Blocks* PublishedBlocks() const noexcept {
        return Published() ? blocks_.get() : nullptr;
    }

    bool Active() const noexcept {
        // This scope is set only by the asynchronous compiler worker loops.
        return enabled_ && FragmentAliasWorker::Active();
    }

    template<class Read, class Open>
    Archive Find(const Recipe& recipe, Read&& read, Open&& open) noexcept {
        if (!Active()) return {};
        try {
            std::call_once(once_, [&] {
                // A failed open disables this optional lookup for this session.
                // Blocks may retain a span into the chosen immutable vector.
                try {
                    if (known_.empty()) {
                        owned_ = read();
                        if (owned_.empty()) return;
                        own_index_.reserve(owned_.size());
                        for (std::size_t i = 0; i < owned_.size(); ++i)
                            own_index_.try_emplace(owned_[i], i);
                    }
                    blocks_ = open(known_.empty() ? owned_ : known_);
                    if (blocks_) published_.store(known_.empty() ? &own_index_ : &index_, std::memory_order_release);
                } catch (...) {
                    blocks_.reset();
                }
            });
            if (!blocks_) return {};
            const auto& map = known_.empty() ? own_index_ : index_;
            const auto it = map.find(recipe);
            if (it != map.end()) return blocks_->Lookup(it->second);
        } catch (...) {
            // File and driver errors must not replace the normal compile path.
        }
        return {};
    }

private:
    const bool enabled_;
    const Entries& known_;
    const Index& index_;
    static_assert(std::atomic<const Index*>::is_always_lock_free);
    std::atomic<const Index*> published_{};
    std::once_flag once_;
    Entries owned_;
    Index own_index_;
    std::unique_ptr<Blocks> blocks_; // destroyed before owned_
};

} // namespace armgt::metal
