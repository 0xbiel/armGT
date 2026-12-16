#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace armgt::metal {

// Each dispatch records both guest ranges (resource 0) and Metal resources.
// Distinct no-copy buffers may share guest pages. Conversely two guest views
// can name the same private texture. Either kind of overlap can require order.
class DispatchAccesses {
public:
    static constexpr std::size_t kCapacity = 96;

    [[nodiscard]] bool Add(std::uintptr_t resource, std::uint64_t offset,
                           std::uint64_t bytes, bool write) noexcept {
        if (!bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset ||
            count_ == kCapacity) return false;
        ranges_[count_++] = {resource, offset, offset + bytes, write};
        return true;
    }

    void Clear() noexcept { count_ = 0; }

    // Merge only after checking against *all* earlier dispatches since
    // the barrier. A single kernel may legally alias its own arguments.
    [[nodiscard]] bool MergeIndependent(const DispatchAccesses& next) noexcept {
        if (count_ + next.count_ > kCapacity) return false;
        for (std::size_t i = 0; i < next.count_; ++i) {
            const auto& a = next.ranges_[i];
            for (std::size_t j = 0; j < count_; ++j) {
                const auto& b = ranges_[j];
                if ((a.write || b.write) && a.resource == b.resource &&
                    a.begin < b.end && b.begin < a.end) return false;
            }
        }
        for (std::size_t i = 0; i < next.count_; ++i) ranges_[count_++] = next.ranges_[i];
        return true;
    }

private:
    struct Range {
        std::uintptr_t resource;
        std::uint64_t begin, end;
        bool write;
    };
    std::array<Range, kCapacity> ranges_;
    std::size_t count_ = 0;
};

// Only this encoder's dispatches participate. Unresolved accesses and
// synchronization outside the batch require explicit ordering.
class ConcurrentDispatchGroup {
public:
    enum class Action { First, Independent, Barrier };

    void Reset() noexcept {
        previous_.Clear();
        ordered_releases_ = 0;
        pending_ = false;
        ordered_ = false;
    }
    void RequireOrder() noexcept { ordered_ = pending_; }

    // The batch's releases are append-only and published after all its kernels.
    // For virtual waits inside this batch, only the first consumer needs to
    // order against the producer. Keep checking aliases among the consumers.
    void RequireRelease(std::size_t index) noexcept {
        if (index >= ordered_releases_) RequireOrder();
    }

    [[nodiscard]] Action Next(const DispatchAccesses* accesses,
                              std::size_t release_count = 0) noexcept {
        if (pending_ && !ordered_ && accesses && previous_.MergeIndependent(*accesses)) {
            return Action::Independent;
        }
        const auto action = pending_ ? Action::Barrier : Action::First;
        ordered_releases_ = release_count;
        previous_.Clear();
        ordered_ = !accesses || !previous_.MergeIndependent(*accesses);
        pending_ = true;
        return action;
    }

private:
    DispatchAccesses previous_;
    std::size_t ordered_releases_ = 0;
    bool pending_ = false;
    bool ordered_ = false;
};

} // namespace armgt::metal
