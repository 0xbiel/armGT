#include "metal_block_range_mask.h"
#include "metal_compute_hazards.h"
#include "metal_uma_reads.h"
#include "test_check.hpp"

#include <algorithm>
#include <random>
#include <vector>

using namespace armgt::metal;

static void CheckWriteMasks() {
    GpuWriteHistory history;
    constexpr std::uint64_t page = 16384;
    constexpr std::uint64_t gib = 1ull << 30;
    history.Add(0, page);
    history.Add(5 * gib, page);
    ARMGT_CHECK(history.MayOverlap(0, 1));
    ARMGT_CHECK(!history.MayOverlap(page, page));
    ARMGT_CHECK(!history.MayOverlap(gib, page));
    ARMGT_CHECK(history.MayOverlap(5 * gib - 1, 2));
    history.Add(16 * gib - 1, 2);
    ARMGT_CHECK(history.MayOverlap(16 * gib - 1, 1));
    ARMGT_CHECK(history.MayOverlap(16 * gib, 1));

    // Exhaust the word and wrap boundaries in a small mask. Check exact
    // membership before the first wrap, then require no lost dependencies.
    BlockRangeMask<0, 2> tiny;
    for (std::uint64_t start = 0; start < 128; ++start) {
        for (std::uint64_t count = 0; count <= 160; ++count) {
            tiny.Clear();
            tiny.Add(start, count);
            for (std::uint64_t i = 0; i < count; ++i) {
                ARMGT_CHECK(tiny.MayOverlap(start + i, 1));
            }
            ARMGT_CHECK(!tiny.MayOverlap(start, 0));
            ARMGT_CHECK(!tiny.MayOverlap(start + count, 1));
            ARMGT_CHECK(!tiny.MayOverlap(0, start));
        }
    }
    tiny.Clear();
    tiny.Add(0, 1);
    tiny.Add(127, 1);
    for (std::uint64_t i = 1; i < 127; ++i) {
        ARMGT_CHECK(!tiny.MayOverlap(i, 127 - i));
        ARMGT_CHECK(tiny.MayOverlap(i, 128 - i));
    }
    tiny.Clear();
    tiny.Add(UINT64_MAX - 1, 16);
    ARMGT_CHECK(tiny.MayOverlap(UINT64_MAX, 1));
    ARMGT_CHECK(!tiny.MayOverlap(0, 1));
}

static void CheckDmaReaders() {
    struct Reader {
        UmaReadRanges reads;
        std::optional<std::uint64_t> event;
    };
    std::array<Reader, 4> commands{};
    const auto wait = [&](std::uint64_t address, std::uint64_t size) {
        return DmaReaderWait(commands, address, size, [](const auto& r) { return r.event; });
    };
    // Two views in one allocation. The newest reader is disjoint and
    // uncommitted. Losing the first view must not lose its dependency.
    commands[0].reads.Record(0x1080, 0x40);
    commands[0].event = 9;
    commands[1].reads.Record(0x1200, 0x80);
    ARMGT_CHECK(wait(0x10bf, 1) == 9);
    ARMGT_CHECK(wait(0x10c0, 0x140) == 0);
    ARMGT_CHECK(!wait(0x10bf, 0x142));
    ARMGT_CHECK(!wait(0x1200, 1));
    commands[1].event = 0;
    commands[2].reads.Record(0x1040, 0x60);
    commands[2].event = 5;
    ARMGT_CHECK(wait(0x1040, 0x200) == 9);
    commands[2].event = 12;
    ARMGT_CHECK(wait(0x1084, 4) == 12);
    commands[2].event.reset();
    ARMGT_CHECK(!wait(0x1084, 4));
    ARMGT_CHECK(wait(0x1084, 0) == 0);
    ARMGT_CHECK(wait(0x1200, 4) == 0);

    // Interleaved bindings force both incremental and sorted coalescing.
    auto& many = commands[3].reads;
    for (unsigned i = 0; i < 2500; ++i) many.Record(0x10000 + (i * 331 % 2500) * 32, 16);
    for (unsigned i = 0; i < 2500; ++i) {
        const auto start = 0x10000 + i * 32;
        ARMGT_CHECK(many.Overlaps(start - 1, 2));
        ARMGT_CHECK(many.Overlaps(start + 15, 1));
        ARMGT_CHECK(!many.Overlaps(start + 16, 16));
    }
    many.Record(0x10010, 0x10);
    ARMGT_CHECK(many.Overlaps(0x1001f, 1));
    ARMGT_CHECK(!many.Overlaps(0x10030, 0x10));

    // Keep an exact hole between every two vertex ranges across several
    // growth cycles. Insert in a different order than the later DMA reads.
    constexpr unsigned count = 22000;
    constexpr std::uint64_t base = 0x40000000;
    for (unsigned i = 0; i < count; ++i) {
        many.Record(base + (i * 331u % count) * 512u, 256);
    }
    commands[3].event = 27;
    for (unsigned i = 0; i < count; ++i) {
        const auto start = base + i * 512u;
        ARMGT_CHECK(wait(start + 255, 1) == 27);
        ARMGT_CHECK(wait(start + 256, 256) == 0);
    }
    for (unsigned i = 0; i < count; i += 2) many.Record(base + i * 512u + 256, 256);
    commands[3].event.reset();
    ARMGT_CHECK(!wait(base + 256, 1));
    ARMGT_CHECK(wait(base + 768, 256) == 0);
    // Hits on older entries in a dirty list can move them to the back.
    // Once a query sorts the list, another hit must leave it searchable.
    UmaReadRanges recent;
    for (const auto offset : {64, 0, 192, 128, 320, 256, 384, 512}) {
        recent.Record(base + offset, 8);
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto offset : {0, 64, 256, 128, 512, 0}) recent.Record(base + offset + 1, 4);
        for (unsigned i = 0; i <= 520; ++i) {
            const bool hit = i % 64 < 8 && i / 64 != 7;
            ARMGT_CHECK(recent.Overlaps(base + i, 1) == hit);
        }
    }
    recent.Record(base + 7, 58);
    ARMGT_CHECK(recent.Overlaps(base + 9, 1));
    ARMGT_CHECK(!recent.Overlaps(base + 72, 56));
    many.Record(UINT64_MAX - 0x10, 0x10);
    ARMGT_CHECK(many.Overlaps(UINT64_MAX - 1, 8));
    ARMGT_CHECK(!many.Overlaps(0, 4));
}

static void CheckInterleavedReads() {
    constexpr std::uint64_t base = 0x8000000000ull;
    constexpr std::size_t extent = 1u << 20;
    std::vector<std::uint8_t> bytes(extent);
    std::mt19937 random(480);
    UmaReadRanges reads;
    for (unsigned i = 0; i < 25000; ++i) {
        const auto start = random() % (extent - 64);
        const auto size = random() % 64;
        std::fill_n(bytes.begin() + start, size, 1);
        reads.Record(base + start, size);
        if (i % 7 == 0) reads.Record(base + start - 1, 0);
        for (auto off : {start, (start + size) % (extent - 64), random() % (extent - 64)}) {
            const auto length = random() % 64;
            const auto end = bytes.begin() + off + length;
            const bool hit = std::find(bytes.begin() + off, end, 1) != end;
            ARMGT_CHECK(reads.Overlaps(base + off, length) == hit);
        }
    }
    for (std::size_t i = 0; i < extent; ++i) {
        ARMGT_CHECK(reads.Overlaps(base + i, 1) == bool(bytes[i]));
    }
}

static void CheckRasterReadSpans() {
    using Epoch = RasterReadSpan::Epoch;
    constexpr std::uint64_t base = 0x8000000000ull;
    constexpr std::uint64_t size = RasterReadSpan::mask + 1;
    RasterReadSpan spans;
    Epoch epoch{1, 2, 3, 4, 5, 6, 7};
    auto& hit = spans.Lookup(epoch, base);
    ARMGT_CHECK(!hit.Covers(spans.serial, base, base + 1));
    hit = {spans.serial, base, base + size};
    ARMGT_CHECK(hit.Covers(spans.serial, base, base + size));
    ARMGT_CHECK(!hit.Covers(spans.serial, base - 1, base + size));
    ARMGT_CHECK(!hit.Covers(spans.serial, base, base + size + 1));
    ARMGT_CHECK(hit.NeedsRecord(base, base + 16));
    ARMGT_CHECK(!hit.NeedsRecord(base + 4, base + 12));
    ARMGT_CHECK(hit.NeedsRecord(base + 32, base + 48));
    ARMGT_CHECK(hit.NeedsRecord(base + 16, base + 32)); // Fill the hole.
    ARMGT_CHECK(!hit.NeedsRecord(base + 24, base + 40));
    for (auto field : {&Epoch::commands, &Epoch::pass, &Epoch::mapping, &Epoch::writes,
                       &Epoch::uma, &Epoch::windows, &Epoch::reads}) {
        ++(epoch.*field);
        auto& next = spans.Lookup(epoch, base + 32);
        ARMGT_CHECK(!next.Covers(spans.serial, base + 32, base + 48));
        next = {spans.serial, base, base + size};
        ARMGT_CHECK(next.NeedsRecord(base + 24, base + 40));
    }

    // Two addresses can share a cache index. Proving one never validates
    // the other, and a serial wrap must evict the earlier proof.
    const auto alias = base + 513 * size;
    ARMGT_CHECK(&spans.Lookup(epoch, alias) == &hit);
    ARMGT_CHECK(!hit.Covers(spans.serial, alias, alias + 1));
    spans.serial = UINT64_MAX;
    hit.serial = 1;
    ++epoch.pass;
    ARMGT_CHECK(!spans.Lookup(epoch, base).Covers(1, base, base + 1));

    std::mt19937 random(480);
    UmaReadRanges reads;
    std::vector<std::uint8_t> bytes(size);
    for (unsigned i = 0; i != 20000; ++i) {
        const auto start = random() % (size - 32);
        const auto length = 1 + random() % 32;
        std::fill_n(bytes.begin() + start, length, 1);
        auto& entry = spans.Lookup(epoch, base + start);
        if (!entry.Covers(spans.serial, base + start, base + start + length)) {
            entry = {spans.serial, base, base + size};
        }
        if (entry.NeedsRecord(base + start, base + start + length)) {
            reads.Record(base + start, length);
        }
        ARMGT_CHECK(!entry.NeedsRecord(base + start, base + start + length));
        const auto probe = random() % size;
        ARMGT_CHECK(reads.Overlaps(base + probe, 1) == bool(bytes[probe]));
    }
    for (std::size_t i = 0; i < size; ++i) {
        ARMGT_CHECK(reads.Overlaps(base + i, 1) == bool(bytes[i]));
    }
}

int main() {
    CheckWriteMasks();
    CheckDmaReaders();
    CheckInterleavedReads();
    CheckRasterReadSpans();
    using enum ConcurrentDispatchGroup::Action;
    ConcurrentDispatchGroup group;
    DispatchAccesses a, b, c;
    ARMGT_CHECK(a.Add(0, 0x1000, 256, true));
    ARMGT_CHECK(a.Add(100, 0, 256, true));
    ARMGT_CHECK(b.Add(0, 0x1100, 32, false));
    ARMGT_CHECK(b.Add(100, 256, 32, false));
    ARMGT_CHECK(c.Add(0, 0x10ff, 2, false));
    ARMGT_CHECK(c.Add(200, 0, 2, false));
    ARMGT_CHECK(group.Next(&a) == First);
    ARMGT_CHECK(group.Next(&b) == Independent);
    ARMGT_CHECK(group.Next(&c) == Barrier); // RAW with non-adjacent dispatch through another UMA window
    ARMGT_CHECK(group.Next(&b) == Independent); // shared read
    ARMGT_CHECK(group.Next(&a) == Barrier); // WAR
    ARMGT_CHECK(group.Next(&a) == Barrier); // WAW
    c.Clear();
    ARMGT_CHECK(c.Add(100, 128, 128, false)); // same Metal object, different guest view
    ARMGT_CHECK(group.Next(&c) == Barrier);
    group.RequireOrder();
    ARMGT_CHECK(group.Next(&b) == Barrier);
    ARMGT_CHECK(group.Next(nullptr) == Barrier);
    ARMGT_CHECK(group.Next(&a) == Barrier);
    group.Reset();
    ARMGT_CHECK(group.Next(nullptr) == First);
    ARMGT_CHECK(group.Next(&c) == Barrier);
    ARMGT_CHECK(group.Next(&c) == Independent);

    group.Reset();
    ARMGT_CHECK(group.Next(&a, 0) == First);
    ARMGT_CHECK(group.Next(&b, 1) == Independent); // no wait on the release yet
    group.RequireRelease(0);
    ARMGT_CHECK(group.Next(&b, 1) == Barrier);
    group.RequireRelease(0);
    ARMGT_CHECK(group.Next(&a, 1) == Independent);
    group.RequireRelease(0);
    ARMGT_CHECK(group.Next(&a, 1) == Barrier); // WAW among consumers
    group.RequireRelease(1);
    ARMGT_CHECK(group.Next(&b, 2) == Barrier); // new release, same label
    group.RequireOrder();
    group.RequireRelease(0);
    ARMGT_CHECK(group.Next(&a, 2) == Barrier); // another wait still needs order
    group.Reset();
    ARMGT_CHECK(group.Next(&a, 0) == First);
    group.RequireRelease(0);
    ARMGT_CHECK(group.Next(&b, 1) == Barrier);
    DispatchAccesses full;
    ARMGT_CHECK(!full.Add(0, UINT64_MAX - 2, 4, true));
    ARMGT_CHECK(!full.Add(0, 0, 0, false));
    for (std::size_t i = 0; i < DispatchAccesses::kCapacity; ++i) {
        ARMGT_CHECK(full.Add(33, 0, 1, false));
    }
    ARMGT_CHECK(!full.Add(0, 1, 2, true));
    ARMGT_CHECK(group.Next(&full) == Barrier);
    ARMGT_CHECK(group.Next(&a) == Barrier);
    ARMGT_CHECK(group.Next(&b) == Independent);
}
