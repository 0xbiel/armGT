#include "metal_cache_limits.h"
#include "metal_prepared_spirv_cache.h"
#include "test_check.hpp"

#include <bit>
#include <cstdlib>

using namespace armgt::metal;

static void TestPreparedSpirvCache() {
    using Words = PreparedSpirvCache::Words;
    PreparedSpirvCache cache(8 * sizeof(std::uint32_t));
    auto output = std::make_shared<const Words>(Words{4, 5});
    auto unchanged = std::make_shared<const Words>();
    // Hash collisions must still compare the complete input. Touch the first
    // shader so that inserting a third evicts only the second.
    cache.Insert(1, {1, 2}, output);
    cache.Insert(1, {1, 3}, std::make_shared<const Words>(Words{6, 7}));
    auto in_use = cache.Find(1, Words{1, 3});
    ARMGT_CHECK(in_use && in_use->front() == 6);
    ARMGT_CHECK(!cache.Find(1, Words{1}));
    ARMGT_CHECK(cache.Find(1, Words{1, 2}) == output);
    cache.Insert(2, {5, 6}, unchanged);
    ARMGT_CHECK(!cache.Find(1, Words{1, 3}));
    ARMGT_CHECK(in_use->back() == 7);
    ARMGT_CHECK(cache.Find(2, Words{5, 6}) == unchanged);
    // Excess capacity counts, and a single oversized shader cannot expel the cache.
    Words huge{7};
    huge.reserve(9);
    cache.Insert(3, std::move(huge), unchanged);
    ARMGT_CHECK(!cache.Find(3, Words{7}));
    ARMGT_CHECK(cache.Find(1, Words{1, 2}) == output);
    cache.Insert(4, Words(8, 1), unchanged);
    ARMGT_CHECK(!cache.Find(1, Words{1, 2}));
    ARMGT_CHECK(!cache.Find(2, Words{5, 6}));
    ARMGT_CHECK(cache.Find(4, Words(8, 1)) == unchanged);
}

int main() {
    TestPreparedSpirvCache();
    constexpr std::size_t mib = 1u << 20;
    constexpr auto normal = CacheLimitsFor(false);
    constexpr auto small = CacheLimitsFor(true);
    static_assert(std::has_single_bit(small.window_bytes) && std::has_single_bit(normal.window_bytes));
    const auto pooled = [](const auto& limits) {
        return limits.upload_slabs * limits.upload_slab_bytes + limits.feedback_bytes +
               limits.raster_bytes + limits.compute_bytes;
    };
    ARMGT_CHECK(pooled(normal) == 480 * mib);
    ARMGT_CHECK(pooled(small) == 88 * mib);
    ARMGT_CHECK(normal.functions == 4096 && small.functions == 384);
    ARMGT_CHECK(normal.prepared_spirv_bytes == 256 * mib && small.prepared_spirv_bytes == 48 * mib);
    ARMGT_CHECK(small.feedback_bytes >= 32 * mib);
    ARMGT_CHECK(small.upload_slab_bytes == normal.upload_slab_bytes);
    ARMGT_CHECK(normal.window_bytes == 4 * mib && normal.max_window_bytes == 4096 * mib);
    ARMGT_CHECK(small.window_bytes == mib && small.max_window_bytes == 640 * mib);
    setenv("ARMGT_LOW_MEMORY", "1", 1);
    ARMGT_CHECK(pooled(CacheLimits()) == pooled(small));
    return 0;
}
