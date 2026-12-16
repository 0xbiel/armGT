#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>

namespace armgt::aot {

// Backings are disjoint and ordered by guest address. A page may be
// protected only when one mapping covers the entire page. Merge adjacent
// complete pages, including pages from different physical allocations.
template <uint64_t PageSize, class Regions, class Protect, class Record>
void ProtectBackedPages(const Regions& regions, uint64_t address, uint64_t size,
                        Protect protect, Record record) {
    static_assert(PageSize > 1 && (PageSize & (PageSize - 1)) == 0);
    if (!address || !size || size > UINT64_MAX - address) return;
    const auto first = std::max<uint64_t>(1, address / PageSize);
    const auto limit = (address + size - 1) / PageSize + 1;
    auto it = regions.upper_bound(first * PageSize);
    if (it != regions.begin()) --it;
    uint64_t start = 0, end = 0;
    const auto flush = [&] {
        if (start == end) return;
        // A missing host mapping can make the range fail. In that case
        // retain the per-page results, including valid pages past a hole.
        const bool ok = protect(start * PageSize, (end - start) * PageSize);
        for (auto page = start; page < end; ++page) {
            if (ok || (end - start > 1 && protect(page * PageSize, PageSize))) {
                record(page * PageSize);
            }
        }
    };
    for (; it != regions.end() && it->first / PageSize < limit; ++it) {
        const auto& b = it->second;
        if (b.size_bytes > UINT64_MAX - b.guest_vaddr) continue;
        const auto begin = std::max(first, b.guest_vaddr / PageSize + (b.guest_vaddr % PageSize != 0));
        const auto stop = std::min(limit, (b.guest_vaddr + b.size_bytes) / PageSize);
        if (begin >= stop) continue;
        if (begin != end) {
            flush();
            start = begin;
        }
        end = stop;
    }
    flush();
}

} // namespace armgt::aot
