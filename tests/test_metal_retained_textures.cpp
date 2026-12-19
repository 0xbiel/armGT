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

void ReboundOwnerIsNotPooled() {
    struct Waiting { unsigned tex, fence; };
    std::vector<unsigned> available{8, 3, 5};
    std::vector<Waiting> pending{{1, 21}, {3, 22}, {7, 23}};
    std::size_t bytes = 6 * 256;
    auto publish = [&](unsigned id) {
        armgt::metal::WithdrawPooledTexture(id, 256, available, pending, bytes);
    };
    publish(3); // old can be immediately reusable or still deferred
    ARMGT_CHECK(bytes == 4 * 256 && available.size() == 2 && pending.size() == 2);
    ARMGT_CHECK(available[0] == 8 && available[1] == 5);
    ARMGT_CHECK(pending[0].fence == 21 && pending[1].fence == 23);
    publish(3);
    publish(9);
    ARMGT_CHECK(bytes == 4 * 256);
    publish(8);
    publish(1);
    ARMGT_CHECK(bytes == 2 * 256 && available.front() == 5 && pending.front().tex == 7);
    for (const auto& entry : pending) available.push_back(entry.tex);
    pending.clear();
    ARMGT_CHECK(std::ranges::find(available, 3) == available.end());
}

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
    for (unsigned filter : {0u,1u,2u,3u}) {
        const auto keep=[filter](unsigned id) { return !filter || id%3 == filter-1; };
        Texture* owner=nullptr;
        const auto matching=std::ranges::count_if(expected,keep);
        ARMGT_CHECK(cache.FindUnique(address,bytes,owner,[&](const auto& t) {return keep(t.id);}) == (matching<2));
        if (matching==1) {
            ARMGT_CHECK(owner && owner->id==*std::ranges::find_if(expected,keep));
        } else {
            ARMGT_CHECK(!owner);
        }
    }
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

void CheckUniquePublication() {
    Cache cache;
    const auto recipe=Texture{8,16,16,1};
    const auto accept=[](const auto&) { return true; };
    Texture* owner=nullptr;
    std::uint64_t first{}, second{};
    cache.Insert(recipe);
    ARMGT_CHECK(cache.FindUnique(8,8,owner,accept,&first) && owner && first);
    cache.TakeOldest();
    ARMGT_CHECK(cache.FindUnique(8,8,owner,accept,&second) && !owner && !second);
    cache.Insert(recipe);
    ARMGT_CHECK(cache.FindUnique(8,8,owner,accept,&second) && owner && second>first);
    cache.Insert(recipe);
    ARMGT_CHECK(!cache.FindUnique(8,8,owner,accept,&second) && !owner && !second);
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
    ReboundOwnerIsNotPooled();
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
    CheckUniquePublication();
    CheckReadbacks();
}
