#include "metal_live_catalog.h"
#include "test_check.hpp"

#include <array>
#include <atomic>
#include <span>
#include <thread>

using namespace armgt::metal;

namespace {
struct Recipe {
    unsigned vertex, fragment, layout;
    bool operator==(const Recipe&) const = default;
};
struct Collide {
    std::size_t operator()(const Recipe&) const { return 0; }
};
struct FakeBlocks {
    std::span<const Recipe> records;
    unsigned Lookup(std::size_t index) const {
        ARMGT_CHECK(index < records.size());
        if (records[index].layout == 0) return 0; // missing archive
        if (records[index].layout == 1) throw 1;  // failed operation
        return unsigned(index + 1);
    }
};
using Catalog = LiveCatalog<Recipe, Collide, FakeBlocks>;
}

int main() {
    const Catalog::Entries empty, known{{11, 7, 2}, {11, 7, 3}, {9, 4, 0}, {12, 4, 1}};
    const Catalog::Index blank, index{{known[0], 0}, {known[1], 1}, {known[2], 2}, {known[3], 3}};
    std::atomic_uint reads{}, opens{};
    auto read = [&] { ++reads; return known; };
    auto open = [&](const Catalog::Entries& entries) {
        ++opens;
        return std::make_unique<FakeBlocks>(std::span<const Recipe>{entries});
    };
    Catalog lazy("1", "learn", empty, blank);
    ARMGT_CHECK(!lazy.Published() && !lazy.Contains(known[0]) && !lazy.PublishedBlocks());
    ARMGT_CHECK(!lazy.Active() && !lazy.Find(known[0], read, open));
    ARMGT_CHECK(!reads && !opens);
    {
        FragmentAliasWorker worker;
        for (const auto* option : std::array<const char*, 4>{nullptr, "", "0", "10"}) {
            Catalog off(option, "current", known, index);
            ARMGT_CHECK(!off.Active() && !off.Find(known[0], read, open));
        }
        Catalog control("1", "record", known, index);
        ARMGT_CHECK(!control.Active() && !control.Find(known[0], read, open));
        ARMGT_CHECK(!reads && !opens);
        Catalog borrowed("1", "auto", known, index);
        ARMGT_CHECK(borrowed.Active() && borrowed.Find(known[1], read, open) == 2);
        ARMGT_CHECK(borrowed.Published() && borrowed.Contains(known[1]) && borrowed.PublishedBlocks());
        ARMGT_CHECK(!borrowed.Contains({11, 7, 44}));
        ARMGT_CHECK(borrowed.Find(known[0], read, open) == 1);
        ARMGT_CHECK(!borrowed.Find({1, 7, 2}, read, open));
        ARMGT_CHECK(!borrowed.Find({11, 4, 2}, read, open));
        ARMGT_CHECK(!borrowed.Find({11, 7, 1}, read, open));
        ARMGT_CHECK(!borrowed.Find(known[2], read, open));
        ARMGT_CHECK(!borrowed.Find(known[3], read, open));
        ARMGT_CHECK(!reads && opens == 1);
    }
    std::array<std::thread, 6> threads;
    for (auto& t : threads) t = std::thread([&] {
        FragmentAliasWorker worker;
        for (unsigned j = 0; j < 128; ++j) {
            ARMGT_CHECK(lazy.Find(known[j % 2], read, open) == j % 2 + 1);
            ARMGT_CHECK(lazy.Published() && lazy.Contains(known[0]) && !lazy.Contains({11, 7, 44}));
            ARMGT_CHECK(!lazy.Find({8, j, 2}, read, open));
        }
    });
    for (auto& t : threads) t.join();
    ARMGT_CHECK(reads == 1 && opens == 2);
    ARMGT_CHECK(!lazy.Active() && lazy.Contains(known[1]) && !lazy.Contains({11, 8, 3}));
    ARMGT_CHECK(!lazy.Find(known[0], read, open));
    {
        FragmentAliasWorker worker;
        Catalog absent("1", "current", empty, blank);
        auto missing = [&] { ++reads; return empty; };
        ARMGT_CHECK(!absent.Find(known[0], missing, open));
        ARMGT_CHECK(!absent.Find(known[0], read, open));
        auto fail = [&]() -> Catalog::Entries { ++reads; throw 1; };
        Catalog broken("1", "current", empty, blank);
        ARMGT_CHECK(!broken.Find(known[0], fail, open));
        ARMGT_CHECK(!broken.Find(known[0], read, open));
        ARMGT_CHECK(reads == 3 && opens == 2);
        ARMGT_CHECK(!broken.Published() && !absent.Published());
        Catalog unavailable("1", "current", known, index);
        auto unavailable_blocks = [](const auto&) { return std::unique_ptr<FakeBlocks>{}; };
        ARMGT_CHECK(!unavailable.Find(known[0], read, unavailable_blocks));
        ARMGT_CHECK(!unavailable.Published() && !unavailable.Contains(known[0]));
    }
}
