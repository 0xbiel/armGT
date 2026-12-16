#include "metal_retained_textures.h"
#include "test_check.hpp"

#include <random>

namespace {

struct Texture {
    std::uint64_t min_addr, max_addr;
    std::size_t allocated_bytes;
    unsigned id;
    bool cpu_readback = false;
    unsigned dirty_levels = 0;
};

using Cache = armgt::metal::RetainedTextures<Texture>;

void Compare(Cache& cache, const std::vector<Texture>& reference,
             std::uint64_t address, std::uint64_t bytes) {
    std::vector<unsigned> expected, found;
    bool odd = false;
    std::size_t allocated = 0;
    for (const auto& entry : reference) {
        allocated += entry.allocated_bytes;
        if (!bytes || entry.max_addr <= address ||
            (entry.min_addr > address && bytes <= entry.min_addr - address)) continue;
        expected.push_back(entry.id);
        odd |= entry.id & 1;
    }
    ARMGT_CHECK(allocated == cache.Bytes() && reference.size() == cache.size());
    ARMGT_CHECK(cache.HasPendingReadbacks() == std::ranges::any_of(reference, [](const auto& t) {
        return t.cpu_readback && t.dirty_levels;
    }));
    ARMGT_CHECK(cache.Overlaps(address, bytes) == !expected.empty());
    ARMGT_CHECK(cache.Any(address, bytes, [](const auto& t) { return t.id % 2; }) == odd);
    for (auto hit : cache.Lookup(address, bytes)) found.push_back(hit.position->id);
    ARMGT_CHECK(found == expected);
    std::ranges::reverse(expected);
    found.clear();
    for (auto hit : cache.Lookup(address, bytes, true)) found.push_back(hit.position->id);
    ARMGT_CHECK(found == expected);
}

void CheckMutations() {
    Cache cache;
    std::vector<Texture> reference;
    std::mt19937 gen(9615);
    for (unsigned step = 0; step < 11000; ++step) {
        const auto address = std::uint64_t{gen() % 4096} * 64;
        const auto length = 1u + gen() % 1536;
        if (reference.empty() || (reference.size() < 1024 && gen() % 4 != 0)) {
            const auto start = step % 8 == 0 ? 32768 : address;
            Texture entry{start, start + (step % 88 == 0 ? 65536 : length), length, step,
                          step % 101 == 0, step % 4};
            cache.Insert(entry);
            reference.push_back(entry);
        } else if (gen() % 3 == 0) {
            ARMGT_CHECK(cache.TakeOldest().id == reference.front().id);
            reference.erase(reference.begin());
        } else {
            // Erase several overlapping textures while retaining neighbors.
            for (auto hit : cache.Lookup(address, length)) {
                if (hit.position->id % 2 == 0) cache.erase(hit.position);
            }
            std::erase_if(reference, [&](const auto& t) {
                return t.id % 2 == 0 && t.min_addr < address + length && t.max_addr > address;
            });
        }
        Compare(cache, reference, address, length);
        Compare(cache, reference, gen() % 262144, 1);
        if (step % 97 == 0) Compare(cache, reference, 0, UINT64_MAX);
        if (step % 211 == 0) Compare(cache, reference, 32768, 0);
    }
    cache.clear();
    ARMGT_CHECK(cache.empty() && cache.Bytes() == 0);
    ARMGT_CHECK(!cache.HasPendingReadbacks());
}

void CheckReadbacks() {
    Cache cache;
    cache.Insert({64, 128, 64, 1, false, 1});
    auto& clean = cache.Insert({64, 128, 64, 2, true, 0});
    ARMGT_CHECK(!cache.HasPendingReadbacks());
    clean.dirty_levels = 2;
    ARMGT_CHECK(cache.HasPendingReadbacks());
    clean.cpu_readback = false;
    ARMGT_CHECK(!cache.HasPendingReadbacks());
    cache.Insert({64, 128, 64, 3, true, 4});
    ARMGT_CHECK(cache.EraseIf([](const auto& t) { return t.id == 2; }) == 1);
    ARMGT_CHECK(cache.HasPendingReadbacks());
    ARMGT_CHECK(cache.Extract(std::next(cache.begin())).id == 3);
    ARMGT_CHECK(!cache.HasPendingReadbacks() && cache.Bytes() == 64);
    cache.Insert({32, 96, 64, 4, true, 8});
    ARMGT_CHECK(cache.EraseIf([](const auto&) { return true; }) == 2);
    ARMGT_CHECK(!cache.HasPendingReadbacks() && cache.empty());
}

} // namespace

int main() {
    Cache cache;
    const std::vector<Texture> data{
        {8, 24, 4, 1}, {4, 8, 8, 2}, {8, 10, 4, 3}, {3, 5, 6, 4}, {UINT64_MAX - 4, UINT64_MAX, 16, 5}};
    for (auto item : data) cache.Insert(item);
    for (std::uint64_t address = 0; address < 27; ++address) {
        for (std::uint64_t size = 0; size < 30; ++size) Compare(cache, data, address, size);
    }
    Compare(cache, data, UINT64_MAX - 4, 8);
    Compare(cache, data, UINT64_MAX, UINT64_MAX);
    Compare(cache, data, 9, UINT64_MAX);
    CheckMutations();
    CheckReadbacks();
}
