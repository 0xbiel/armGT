#include "metal_protected_pages.h"
#include "test_check.hpp"

#include <array>
#include <random>
#include <unordered_map>
#include <unordered_set>

using namespace armgt;

int main() {
    metal::ProtectedPages pages;
    constexpr std::uint64_t block = 1ull << 30;
    constexpr auto top = kLiverpoolGpuAddressLimit;
    constexpr std::uint64_t keys[] = {
        0, 1, kPs4PageSize, 63 * kPs4PageSize, 64 * kPs4PageSize,
        block - kPs4PageSize, block, block + kPs4PageSize,
        top - kPs4PageSize, top, top + kPs4PageSize, UINT64_MAX
    };
    ARMGT_CHECK(pages.empty());
    for (auto key : keys) {
        ARMGT_CHECK(!pages.contains(key));
        ARMGT_CHECK(!pages.erase(key));
        pages.insert(key);
        pages.insert(key);
        ARMGT_CHECK(pages.contains(key));
    }
    for (auto key : keys) {
        ARMGT_CHECK(!pages.empty());
        ARMGT_CHECK(pages.erase(key));
        ARMGT_CHECK(!pages.erase(key));
        ARMGT_CHECK(!pages.contains(key));
    }
    ARMGT_CHECK(pages.empty());

    // Alternate long contiguous changes with individual page queries across
    // both the bitmap block boundary and the end of the GPU address range.
    std::mt19937 rng{19};
    std::unordered_set<std::uint64_t> expected;
    for (int i = 0; i < 2048; ++i) {
        auto base = (rng() & 1 ? block : top) - 1024 * kPs4PageSize;
        base += (rng() % 2048) * kPs4PageSize;
        const unsigned n = 1 + rng() % 256;
        const bool insert = rng() & 1;
        for (unsigned j = 0; j < n; ++j) {
            const auto key = base + j * kPs4PageSize;
            ARMGT_CHECK(pages.contains(key) == expected.contains(key));
            if (insert) {
                pages.insert(key);
                expected.insert(key);
            } else {
                ARMGT_CHECK(pages.erase(key) == (expected.erase(key) != 0));
            }
            ARMGT_CHECK(pages.empty() == expected.empty());
        }
    }
    for (auto key : expected) ARMGT_CHECK(pages.erase(key));
    ARMGT_CHECK(pages.empty());

    metal::WatchedPages<unsigned> owners;
    std::unordered_map<std::uint64_t, unsigned> refs;
    for (unsigned i = 0; i < 4096; ++i) {
        auto p = keys[rng() % std::size(keys)];
        switch (rng() % 8) {
        case 0:
            ARMGT_CHECK(owners.erase(p) == (refs.erase(p) != 0));
            break;
        case 1:
            if (auto it = owners.find(p); it != owners.end()) owners.erase(it);
            refs.erase(p);
            break;
        case 2: {
            const auto last = keys[rng() % std::size(keys)];
            const auto removed = std::erase_if(refs, [&](const auto& item) {
                return item.first >= p && item.first <= last;
            });
            ARMGT_CHECK(owners.erase_range(p, last) == (removed != 0));
            break;
        }
        default:
            ++owners[p];
            ++refs[p];
            break;
        }
        if (i % 271 == 270) {
            refs.clear();
            owners.clear();
        }
        ARMGT_CHECK(owners.size() == refs.size());
        for (auto key : keys) {
            ARMGT_CHECK(owners.contains(key) == refs.contains(key));
            if (refs.contains(key)) {
                ARMGT_CHECK(owners.find(key) != owners.end());
                ARMGT_CHECK(owners.find(key)->second == refs.at(key));
            }
        }
    }
}
