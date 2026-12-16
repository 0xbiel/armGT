#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace armgt::metal {

// A clean mapping can cover several nearby descriptors. Keep its proof
// separate from the exact interval the command buffer has read.
struct RasterReadSpan {
    struct Epoch {
        std::uint64_t commands, pass, mapping, writes, uma, windows, reads;
        bool operator==(const Epoch&) const = default;
    };
    struct Entry {
        std::uint64_t serial = 0;
        std::uint64_t low = 0;
        std::uint64_t high = 0;
        std::uint64_t seen_low = 0;
        std::uint64_t seen_high = 0;
        bool Covers(std::uint64_t tag, std::uint64_t a, std::uint64_t end) const noexcept {
            return serial == tag && low <= a && end <= high;
        }
        // Only a connected interval may stand in for past RecordUmaRead
        // calls. A disjoint read starts a new interval. Never bridge a hole.
        bool NeedsRecord(std::uint64_t a, std::uint64_t end) noexcept {
            if (seen_low <= a && end <= seen_high) return false;
            if (a <= seen_high && end >= seen_low) {
                seen_low = std::min(a, seen_low);
                seen_high = std::max(end, seen_high);
            } else {
                seen_low = a;
                seen_high = end;
            }
            return true;
        }
    };
    static constexpr auto shift = 16;
    static constexpr std::uint64_t mask = (std::uint64_t{1} << shift) - 1;
    Epoch epoch{};
    std::uint64_t serial = 1;
    std::array<Entry, 512> entries{};
    Entry& Lookup(const Epoch& current, std::uint64_t address) {
        if (epoch != current) {
            epoch = current;
            if (++serial == 0) { entries = {}; serial = 1; }
        }
        const auto key = address >> shift;
        return entries[(key ^ (key >> 9)) & (entries.size() - 1)];
    }
};

// Keep the bytes used by a command buffer independent of no-copy Metal views.
// A larger or overlapping view can replace an earlier view before retirement.
class UmaReadRanges {
public:
    void Record(std::uint64_t address, std::uint64_t size) {
        if (!size) return;
        const auto end = End(address, size);
        min_ = std::min(address, min_);
        max_ = std::max(end, max_);
        const auto count = ranges_.size();
        if (count) {
            auto& last = ranges_.back();
            if ((address <= last.end) & (end >= last.begin)) {
                if (address < last.begin) {
                    last.begin = address;
                    if (indexed_ == count) --indexed_;
                }
                last.end = std::max(end, last.end);
                return;
            }
            // Avoid searching a recent history for short draw lists. On
            // long ones coalesce repeats in the unindexed suffix only.
            if (count >= kLargeList) {
                const auto first = std::max(indexed_, count - 8);
                for (auto i = count - 1; i > first; --i) {
                    auto& r = ranges_[i - 1];
                    if ((address > r.end) | (end < r.begin)) continue;
                    r = {std::min(address, r.begin), std::max(end, r.end)};
                    std::swap(last, r);
                    return;
                }
            }
        } else {
            ranges_.reserve(64);
        }
        const bool append_sorted = indexed_ == count && (!count || address > ranges_.back().end);
        ranges_.push_back({address, end});
        if (append_sorted) ++indexed_;
        if (ranges_.size() >= next_compaction_) Compact();
    }

    [[nodiscard]] bool Overlaps(std::uint64_t address, std::uint64_t size) const {
        const auto end = End(address, size);
        if (!size || address >= max_ || end <= min_) return false;
        // A command may retire without a query. Probe new reads directly
        // until they dominate a large list or the scans justify sorting.
        // An interleaved ACE query must not re-sort thousands of earlier
        // bindings on every extension of the draw list.
        const auto count = ranges_.size();
        if (indexed_ != count) {
            if ((count >= kLargeList && indexed_ < count / 4) || scanned_ >= 16 * count) {
                Compact();
            } else {
                for (std::size_t i = count; i > indexed_; --i) {
                    const auto& r = ranges_[i - 1];
                    if ((r.begin < end) & (r.end > address)) {
                        scanned_ += count - i + 1;
                        return true;
                    }
                }
                scanned_ += count - indexed_;
            }
        }
        const auto last = ranges_.begin() + indexed_;
        const auto it = std::lower_bound(ranges_.begin(), last, address,
            [](const Range& r, std::uint64_t a) { return r.end <= a; });
        return it != last && it->begin < end;
    }

private:
    struct Range { std::uint64_t begin, end; };

    static std::uint64_t End(std::uint64_t address, std::uint64_t size) {
        return size > UINT64_MAX - address ? UINT64_MAX : address + size;
    }

    void Compact() const {
        if (indexed_ == ranges_.size()) {
            next_compaction_ = 2 * indexed_;
            return;
        }
        std::sort(ranges_.begin(), ranges_.end(), [](const Range& a, const Range& b) {
            return a.begin < b.begin;
        });
        std::size_t out = 0;
        for (const auto& r : ranges_) {
            if (out && r.begin <= ranges_[out - 1].end) {
                ranges_[out - 1].end = std::max(ranges_[out - 1].end, r.end);
            } else {
                ranges_[out++] = r;
            }
        }
        ranges_.resize(out);
        indexed_ = out;
        scanned_ = 0;
        next_compaction_ = std::max(kInitialCompaction, 2 * out);
    }

    static constexpr std::size_t kLargeList = 256;
    static constexpr std::size_t kInitialCompaction = 8192;
    std::uint64_t min_ = UINT64_MAX;
    std::uint64_t max_ = 0;
    mutable std::vector<Range> ranges_;
    // The prefix is sorted and disjoint. The remaining reads may overlap it.
    mutable std::size_t indexed_ = 0;
    mutable std::size_t scanned_ = 0;
    mutable std::size_t next_compaction_ = kInitialCompaction;
};

// Zero means queue order is enough. An uncommitted reader on another
// command buffer or a cross-queue reader with no signal requires a fallback.
template<class Readers, class Order>
[[nodiscard]] std::optional<std::uint64_t> DmaReaderWait(
    const Readers& readers, std::uint64_t address, std::uint64_t size, Order order) {
    std::uint64_t wait = 0;
    for (const auto& entry : readers) {
        if (!entry.reads.Overlaps(address, size)) continue;
        const auto event = order(entry);
        if (!event) return std::nullopt;
        wait = std::max(wait, *event);
    }
    return wait;
}

} // namespace armgt::metal
