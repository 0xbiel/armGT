#include "armgt/guest_memory_map.hpp"
#include "armgt/native_memory_backing.hpp"
#include "armgt/pm4_parser.hpp"
#include "armgt/uniform_bytes.hpp"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
std::uint32_t MakeType3(std::uint32_t opcode, std::uint32_t body_dwords) {
    return (3u << 30) | ((body_dwords - 1u) << 16) | (opcode << 8);
}

void TestUniformBytes() {
    using armgt::IsAllZeroBytes;
    using armgt::IsUniformByte;
    std::uint8_t actual = 1;
    ARMGT_CHECK(IsAllZeroBytes(nullptr, 0) && IsUniformByte(nullptr, 0, actual) && actual == 0);
    const auto page = static_cast<std::size_t>(getpagesize());
    auto* region = static_cast<std::uint8_t*>(mmap(nullptr, page * 3, PROT_NONE,
                                                    MAP_PRIVATE | MAP_ANON, -1, 0));
    ARMGT_CHECK(region != MAP_FAILED);
    auto* p = region + page;
    ARMGT_CHECK(mprotect(p, page, PROT_READ | PROT_WRITE) == 0);
    for (unsigned fill = 0; fill <= 255; ++fill) {
        std::memset(p, fill, page);
        for (const auto length : {1u, 7u, 8u, 15u, 16u, 23u, 24u, 63u, 64u, 127u, 511u, 512u, 513u,
                                  991u, 1023u, 1024u, 1055u}) {
            const auto* start = p + page - length;
            ARMGT_CHECK(IsAllZeroBytes(start, length) == (fill == 0));
            ARMGT_CHECK(IsUniformByte(start, length, actual) && actual == fill);
        }
    }
    for (const auto fill : {0, 0x55, 0xff}) {
        std::memset(p, fill, page);
        constexpr unsigned size = 1057;
        for (std::size_t offset = 0; offset < 16; ++offset) {
            for (std::size_t i = 0; i < size; ++i) {
                p[offset + i] ^= 1u << (i % 8);
                ARMGT_CHECK(!IsUniformByte(p + offset, size, actual));
                ARMGT_CHECK(!IsAllZeroBytes(p + offset, size));
                p[offset + i] ^= 1u << (i % 8);
            }
        }
        ARMGT_CHECK(IsUniformByte(p, page, actual) && actual == fill);
    }
    ARMGT_CHECK(munmap(region, page * 3) == 0);
}
} // namespace

int main() {
    TestUniformBytes();
    ARMGT_CHECK(setenv("ARMGT_LOW_MEMORY", "1", 1) == 0);
    char tmpl[] = "/tmp/armgt_backing_test_XXXXXX";
    int fd = ::mkstemp(tmpl);
    ARMGT_CHECK(fd >= 0);
    const std::string backing_path(tmpl);

    constexpr std::uint64_t kRegionSize = 256 * 1024; // 16 PS4 pages
    constexpr std::uint64_t kGuestBase = 0x00000002'00000000ull;
    ARMGT_CHECK(::ftruncate(fd, static_cast<off_t>(kRegionSize)) == 0);

    void* guest_view = ::mmap(nullptr, kRegionSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ARMGT_CHECK(guest_view != MAP_FAILED);

    {
        // The D16 clear proof must inspect the current bytes of every mapping.
        constexpr auto half = kRegionSize / 2;
        armgt::GuestMemoryMap probe;
        ARMGT_CHECK(probe.MapRegion(0, kGuestBase, half, 0, 3, backing_path.c_str()) == armgt::Status::Ok);
        ARMGT_CHECK(probe.MapRegion(1, kGuestBase + half, half, half, 3, backing_path.c_str()) == armgt::Status::Ok);
        auto* bytes = static_cast<std::uint8_t*>(guest_view);
        const auto read = [&] { return probe.ReadCpuUniformByte(kGuestBase, kRegionSize); };
        ARMGT_CHECK(read() == 0);
        std::memset(bytes, 0xff, kRegionSize);
        ARMGT_CHECK(read() == 0xff);
        for (auto offset : std::array<std::uint64_t, 4>{0, half - 1, half, kRegionSize - 1}) {
            bytes[offset] = 0xfe;
            ARMGT_CHECK(!read());
            bytes[offset] = 0xff;
            ARMGT_CHECK(read() == 0xff);
        }
        std::memset(bytes + half, 0x34, half);
        ARMGT_CHECK(!read());
        std::memset(bytes, 0x34, half);
        ARMGT_CHECK(read() == 0x34);
        probe.MarkGpuWritten(kGuestBase + half + 7, 1);
        ARMGT_CHECK(!read());
        ARMGT_CHECK(probe.ReadCpuUniformByte(kGuestBase + half, 7) == 0x34);
        probe.ClearSubresourceGpuWritten(kGuestBase + half + 7, 1);
        ARMGT_CHECK(read() == 0x34);
        ARMGT_CHECK(!probe.ReadCpuUniformByte(kGuestBase, 0));
        ARMGT_CHECK(!probe.ReadCpuUniformByte(UINT64_MAX - 5, 6));
        ARMGT_CHECK(!probe.ReadCpuUniformByte(kGuestBase - 1, 2));
        ARMGT_CHECK(!probe.ReadCpuUniformByte(kGuestBase + kRegionSize - 1, 2));
        ARMGT_CHECK(probe.UnmapRegion(1) == armgt::Status::Ok);
        ARMGT_CHECK(!read());
        ARMGT_CHECK(probe.MapRegion(1, kGuestBase + half, half, 0, 3, backing_path.c_str()) == armgt::Status::Ok);
        ARMGT_CHECK(!read());
        // Overflow the small alias index to exercise the exact check under the same lock.
        for (std::uint32_t slot = 2; slot < 10; ++slot) {
            ARMGT_CHECK(probe.MapRegion(slot, kGuestBase + slot * half, half, 0, 3,
                                       backing_path.c_str()) == armgt::Status::Ok);
        }
        ARMGT_CHECK(!read());
        std::memset(bytes, 0, kRegionSize);
    }

    armgt::GuestMemoryMap mem;
    ARMGT_CHECK(mem.MapRegion(0, kGuestBase, kRegionSize, 0, 3, backing_path.c_str()) == armgt::Status::Ok);
    ARMGT_CHECK(mem.ActiveRegionCount() == 1);
    {
        constexpr auto p = armgt::kPs4PageSize;
        constexpr auto base = kGuestBase + 4 * kRegionSize;
        std::array<armgt::RegionOpPayload, 4> requests{{
            {23, 3, base, p, 3 * p}, {7, 3, base + p, p, p},
            {13, 3, base + 2 * p, p, 3 * p}, {2, 3, base + 3 * p, p, 2 * p},
        }};
        const std::array<std::uint16_t, 4> slots{23, 7, 13, 2};
        std::size_t done = 0;
        std::uint64_t retired = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const auto before = mem.RendererWriteSequence();
            ARMGT_CHECK(mem.MapNewRegions(requests, backing_path.c_str(), done) == armgt::Status::Ok);
            ARMGT_CHECK(done == slots.size() && mem.ActiveRegionCount() == 5);
            ARMGT_CHECK(mem.IsValidMapping(base, 4 * p) && !mem.IsValidMapping(base, 4 * p + 1));
            ARMGT_CHECK(mem.WrittenSince(before, {kGuestBase + 3 * p, p}));
            ARMGT_CHECK(!mem.WrittenSince(before, {kGuestBase + 5 * p, p}));
            ARMGT_CHECK(mem.MayAlias({base, 4}, {base + 2 * p, 4}));
            ARMGT_CHECK(!mem.MayAlias({base, 4}, {base + p, 4}));
            ARMGT_CHECK(!mem.HasUniqueBacking({base, p}));
            const auto original = mem.FindUmaRegion(base, p);
            const auto alias = mem.FindUmaRegion(base + 2 * p, p);
            ARMGT_CHECK(original && alias && original->mapping_id != alias->mapping_id);
            ARMGT_CHECK(original->mapping_id != retired);
            retired = original->mapping_id;
            const std::uint32_t marker = 0x32105678 + pass;
            ARMGT_CHECK(mem.WriteDirect(base, &marker, sizeof(marker)));
            std::uint32_t copy = 0;
            ARMGT_CHECK(mem.ReadNonFaulting(base + 2 * p, &copy, sizeof(copy)) && copy == marker);
            ARMGT_CHECK(mem.ReadNonFaulting(kGuestBase + 3 * p, &copy, sizeof(copy)) && copy == marker);
            const std::array<std::uint16_t, 2> wrong_order{23, 13};
            ARMGT_CHECK(!mem.UnmapContiguousRegions(wrong_order));
            ARMGT_CHECK(mem.HasUmaMapping(retired, base, p));
            const auto cursor = mem.RendererWriteSequence();
            ARMGT_CHECK(mem.UnmapContiguousRegions(slots));
            ARMGT_CHECK(mem.WrittenSince(cursor, {kGuestBase + 3 * p, p}));
            ARMGT_CHECK(!mem.WrittenSince(cursor, {kGuestBase, p}));
            ARMGT_CHECK(mem.ActiveRegionCount() == 1 && !mem.HasFileAliases());
            ARMGT_CHECK(!mem.HasUmaMapping(retired, base, p) && !mem.IsValidMapping(base, p));
        }
        requests[1].region_slot = requests[0].region_slot;
        ARMGT_CHECK(mem.MapNewRegions(requests, backing_path.c_str(), done) == armgt::Status::InvalidArg);
        ARMGT_CHECK(!done && mem.ActiveRegionCount() == 1);
        std::memset(static_cast<std::byte*>(guest_view) + 3 * p, 0, sizeof(std::uint32_t));
    }
    {
        const auto name = "/armgt-test-" + std::to_string(getpid());
        int direct = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        ARMGT_CHECK(direct >= 0);
        ARMGT_CHECK(shm_unlink(name.c_str()) == 0);
        ARMGT_CHECK(ftruncate(direct, 2 * kRegionSize + armgt::kPs4PageSize) == 0);
        ARMGT_CHECK(setenv(armgt::kNativeDirectFdEnv, std::to_string(direct).c_str(), 1) == 0);
        const auto first = kGuestBase + 2 * kRegionSize;
        const auto second = first + kRegionSize;
        // A GUI launch can have fewer file descriptors than guest mapping slots.
        // Leave one descriptor for opening the backing of each new mmap.
        struct rlimit original_limit{};
        ARMGT_CHECK(getrlimit(RLIMIT_NOFILE, &original_limit) == 0);
        const int next_fd = dup(direct);
        ARMGT_CHECK(next_fd >= 0);
        close(next_fd);
        auto limit = original_limit;
        limit.rlim_cur = static_cast<rlim_t>(next_fd) + 1;
        ARMGT_CHECK(setrlimit(RLIMIT_NOFILE, &limit) == 0);
        for (auto [slot, base] : {std::pair{1u, first}, std::pair{2u, second}}) {
            ARMGT_CHECK(mem.MapRegion(slot, base, armgt::kPs4PageSize, armgt::kPs4PageSize,
                                      3, armgt::kNativeDirectBacking) == armgt::Status::Ok);
        }
        ARMGT_CHECK(setrlimit(RLIMIT_NOFILE, &original_limit) == 0);
        ARMGT_CHECK(mem.MayAlias({first, 4}, {second, 4}));
        ARMGT_CHECK(!mem.MayAlias({first, 4}, {kGuestBase + armgt::kPs4PageSize, 4}));
        const std::uint32_t value = 0x1234;
        std::uint32_t read = 0;
        ARMGT_CHECK(mem.WriteDirect(first, &value, sizeof(value)));
        ARMGT_CHECK(mem.ReadNonFaulting(second, &read, sizeof(read)) && read == value);
        ARMGT_CHECK(mem.UnmapRegion(1) == armgt::Status::Ok);
        ARMGT_CHECK(mem.UnmapRegion(2) == armgt::Status::Ok);
        // A streamed read can begin off a page boundary and span adjacent
        // mappings. Check nonzero backing offsets, repeated reads through
        // the region hint, and the fallback with no spare descriptor.
        ARMGT_CHECK(mem.MapRegion(1, first, kRegionSize, armgt::kPs4PageSize,
                                  3, armgt::kNativeDirectBacking, false) == armgt::Status::Ok);
        const auto original_map = mem.FindUmaRegion(first, 1);
        ARMGT_CHECK(original_map && original_map->mapping_id);
        ARMGT_CHECK(mem.MapRegion(2, second, kRegionSize, kRegionSize + armgt::kPs4PageSize,
                                  3, armgt::kNativeDirectBacking, false) == armgt::Status::Ok);
        const auto original_id = original_map->mapping_id;
        ARMGT_CHECK(mem.HasUmaMapping(original_id, first, kRegionSize));
        ARMGT_CHECK(!mem.HasUmaMapping(original_id, first + 1, kRegionSize));
        ARMGT_CHECK(!mem.HasUmaMapping(original_id, first, 0));
        ARMGT_CHECK(!mem.HasUmaMapping(original_id, UINT64_MAX, 2));
        ARMGT_CHECK(!mem.HasUmaMapping(0, first, 1));
        constexpr auto length = kRegionSize - 37;
        ARMGT_CHECK(mem.PreferTransientRead(length));
        ARMGT_CHECK(!mem.PreferTransientRead(16));
        std::vector<std::uint8_t> expected(length), actual(length);
        for (std::size_t i = 0; i < length; ++i) expected[i] = (i * 13 + (i >> 11)) & 255;
        const auto check = [&](std::uint64_t va) {
            std::fill(actual.begin(), actual.end(), 0);
            bool owned = true;
            ARMGT_CHECK(mem.ReadSubresource(va, actual.data(), actual.size(), &owned));
            ARMGT_CHECK(!owned && actual == expected);
        };
        ARMGT_CHECK(mem.WriteDirect(first + 29, expected.data(), length));
        struct Visit {
            std::span<const std::uint8_t> expected;
            unsigned calls = 0;
        } visit{expected};
        const auto inspect = [](void* context, std::span<const std::byte> source) noexcept {
            auto& v = *static_cast<Visit*>(context);
            ++v.calls;
            ARMGT_CHECK(v.expected.size() == source.size());
            ARMGT_CHECK(std::memcmp(v.expected.data(), source.data(), source.size()) == 0);
        };
        ARMGT_CHECK(mem.VisitCpuSubresource(first + 29, length, inspect, &visit));
        ARMGT_CHECK(visit.calls == 1);
        ARMGT_CHECK(!mem.VisitCpuSubresource(first, 0, inspect, &visit));
        ARMGT_CHECK(!mem.VisitCpuSubresource(UINT64_MAX - 1, 4, inspect, &visit));
        ARMGT_CHECK(!mem.VisitCpuSubresource(first - 1, length, inspect, &visit));
        ARMGT_CHECK(!mem.VisitCpuSubresource(first, length, nullptr, nullptr));
        ARMGT_CHECK(setrlimit(RLIMIT_NOFILE, &limit) == 0);
        check(first + 29);
        check(first + 29);
        const int occupied = dup(direct);
        ARMGT_CHECK(occupied == next_fd);
        check(first + 29);
        ARMGT_CHECK(mem.VisitCpuSubresource(first + 29, length, inspect, &visit));
        ARMGT_CHECK(visit.calls == 2);
        ARMGT_CHECK(close(occupied) == 0);
        ARMGT_CHECK(setrlimit(RLIMIT_NOFILE, &original_limit) == 0);
        // The bridge reads the same depth slices frame after frame. A write
        // through another mapping must be visible without a renderer write.
        mem.SetSingleThreadOwner(true);
        ARMGT_CHECK(mem.SingleThreadOwner());
        mem.SetAsyncReaders(true);
        ARMGT_CHECK(!mem.SingleThreadOwner());
        mem.SetSingleThreadOwner(false);
        mem.SetSingleThreadOwner(true);
        ARMGT_CHECK(!mem.SingleThreadOwner());
        mem.SetAsyncReaders(false);
        ARMGT_CHECK(mem.SingleThreadOwner());
        mem.SetAsyncReaders(true);
        mem.SetSingleThreadOwner(false);
        mem.SetAsyncReaders(false);
        ARMGT_CHECK(!mem.SingleThreadOwner());
        mem.SetSingleThreadOwner(true);
        check(first + 29);
        auto* writer = static_cast<std::uint8_t*>(mmap(nullptr, kRegionSize, PROT_READ | PROT_WRITE,
                                                       MAP_SHARED, direct, armgt::kPs4PageSize));
        ARMGT_CHECK(writer != MAP_FAILED);
        for (const auto offset : std::array<std::size_t, 3>{0, length / 2, length - 1}) {
            expected[offset] ^= 0x9a;
            writer[offset + 29] = expected[offset];
            check(first + 29);
        }
        ARMGT_CHECK(munmap(writer, kRegionSize) == 0);
        mem.MarkGpuWritten(first + 100, 4);
        ARMGT_CHECK(!mem.VisitCpuSubresource(first + 29, length, inspect, &visit));
        mem.ClearSubresourceGpuWritten(first + 100, 4);
        check(first + 29);

        // Replace the same slot and VA with a different extent, then unmap
        // and restore the first one. Neither read may see the previous bytes.
        expected.front() ^= 0x5c;
        ARMGT_CHECK(mem.WriteDirect(second + 29, expected.data(), length));
        ARMGT_CHECK(mem.MapRegion(1, first, kRegionSize, kRegionSize + armgt::kPs4PageSize,
                                  3, armgt::kNativeDirectBacking, false) == armgt::Status::Ok);
        const auto changed = mem.FindUmaRegion(first, kRegionSize);
        ARMGT_CHECK(changed && mem.HasUmaMapping(changed->mapping_id, first, kRegionSize));
        ARMGT_CHECK(!mem.HasUmaMapping(original_id, first, 1));
        check(first + 29);
        ARMGT_CHECK(mem.UnmapRegion(1) == armgt::Status::Ok);
        ARMGT_CHECK(!mem.HasUmaMapping(changed->mapping_id, first, 1));
        ARMGT_CHECK(!mem.VisitCpuSubresource(first + 29, length, inspect, &visit));
        expected.front() ^= 0x5c;
        ARMGT_CHECK(mem.MapRegion(1, first, kRegionSize, armgt::kPs4PageSize,
                                  3, armgt::kNativeDirectBacking, false) == armgt::Status::Ok);
        ARMGT_CHECK(!mem.HasUmaMapping(original_id, first, 1));
        ARMGT_CHECK(!mem.HasUmaMapping(changed->mapping_id, first, 1));
        check(first + 29);
        mem.SetSingleThreadOwner(false);
        constexpr auto split = kRegionSize / 2 - 3;
        ARMGT_CHECK(mem.WriteDirect(second - split, expected.data(), split));
        ARMGT_CHECK(mem.WriteDirect(second, expected.data() + split, length - split));
        check(second - split);
        ARMGT_CHECK(!mem.VisitCpuSubresource(second - split, length, inspect, &visit));
        mem.MarkGpuWritten(second + 16, 8);
        ARMGT_CHECK(!mem.VisitCpuSubresource(second, length, inspect, &visit));
        ARMGT_CHECK(!mem.VisitCpuSubresource(second + 15, 2, inspect, &visit));
        ARMGT_CHECK(visit.calls == 2);
        visit.expected = std::span{expected}.subspan(split, 16);
        ARMGT_CHECK(mem.VisitCpuSubresource(second, 16, inspect, &visit));
        ARMGT_CHECK(visit.calls == 3);
        bool owned = false;
        ARMGT_CHECK(mem.ReadSubresource(second - split, actual.data(), actual.size(), &owned) && owned);
        mem.ClearSubresourceGpuWritten(second + 16, 8);
        ARMGT_CHECK(mem.UnmapRegion(1) == armgt::Status::Ok);
        ARMGT_CHECK(mem.UnmapRegion(2) == armgt::Status::Ok);
        unsetenv(armgt::kNativeDirectFdEnv);
        close(direct);
    }

    // 0. Renderer writes and ownership changes are logged in order; a stale cursor reports loss.
    {
        std::uint64_t cursor = mem.RendererWriteSequence();
        std::vector<armgt::GuestMemoryRange> seen;
        ARMGT_CHECK(mem.RendererWritesSince(cursor, seen) && seen.empty());
        const std::uint32_t word = 7;
        ARMGT_CHECK(mem.WriteDirect(kGuestBase + 64, &word, sizeof(word)));
        ARMGT_CHECK(mem.WriteDirect(kGuestBase + 64, &word, sizeof(word)));
        mem.MarkGpuWritten(kGuestBase + 4096, 256);
        mem.ClearSubresourceGpuWritten(kGuestBase + 4096, 256);
        // Consecutive writes of one range coalesce.
        ARMGT_CHECK(mem.RendererWritesSince(cursor, seen) && seen.size() == 2);
        ARMGT_CHECK(seen[0].address == kGuestBase + 64 && seen[0].size == sizeof(word));
        ARMGT_CHECK(seen[1].address == kGuestBase + 4096 && seen[1].size == 256);
        ARMGT_CHECK(mem.RendererWritesSince(cursor, seen) && seen.empty());
        // A cursor past a coalesced repeat still observes the repeated write.
        ARMGT_CHECK(mem.WriteDirect(kGuestBase + 128, &word, sizeof(word)));
        ARMGT_CHECK(mem.RendererWritesSince(cursor, seen) && seen.size() == 1);
        ARMGT_CHECK(mem.WriteDirect(kGuestBase + 128, &word, sizeof(word)));
        ARMGT_CHECK(mem.RendererWritesSince(cursor, seen) && seen.size() == 1 &&
                    seen[0].address == kGuestBase + 128);
        std::uint64_t stale = cursor;
        for (std::size_t i = 0; i < armgt::GuestMemoryMap::kMaxRendererWriteLog + 2; ++i) {
            ARMGT_CHECK(mem.WriteDirect(kGuestBase + 4 * (i % 2048), &word, sizeof(word)));
        }
        ARMGT_CHECK(!mem.RendererWritesSince(stale, seen) && seen.empty());
        ARMGT_CHECK(stale == mem.RendererWriteSequence());
        ARMGT_CHECK(mem.RendererWritesSince(stale, seen) && seen.empty());
        std::memset(mem.Translate(kGuestBase, 8192), 0, 8192);
    }

    // 1. Verify zero-copy visibility from guest write -> arm64 daemon read.
    auto* guest_u32 = static_cast<std::uint32_t*>(guest_view);
    guest_u32[0] = 0xCAFEBABEu;
    guest_u32[1] = 0xDEADBEEFu;

    std::uint32_t readback[2]{};
    bool has_gpu_write = true;
    ARMGT_CHECK(mem.ReadNonFaulting(kGuestBase, readback, sizeof(readback), &has_gpu_write));
    ARMGT_CHECK(readback[0] == 0xCAFEBABEu && readback[1] == 0xDEADBEEFu);
    ARMGT_CHECK(!has_gpu_write);

    // A descriptor may span two adjacent guest mappings backed by nonadjacent host views.
    const auto adjacent = kGuestBase + kRegionSize;
    ARMGT_CHECK(mem.MapRegion(1, adjacent, armgt::kPs4PageSize, 0, 3,
                              backing_path.c_str()) == armgt::Status::Ok);
    guest_u32[kRegionSize / sizeof(std::uint32_t) - 1] = 0x486A9072u;
    ARMGT_CHECK(mem.IsValidMapping(adjacent - 4, sizeof(readback)));
    ARMGT_CHECK(mem.ReadNonFaulting(adjacent - 4, readback, sizeof(readback), &has_gpu_write));
    ARMGT_CHECK(readback[0] == 0x486A9072u && readback[1] == 0xCAFEBABEu);
    ARMGT_CHECK(mem.MayAlias({kGuestBase + 4, 4}, {adjacent, 8}));
    ARMGT_CHECK(!mem.MayAlias({kGuestBase + 8, 4}, {adjacent, 8}));
    ARMGT_CHECK(mem.MayAlias({adjacent - 4, 8}, {kGuestBase, 4}));
    ARMGT_CHECK(!mem.HasUniqueBacking({kGuestBase + 4, 4}));
    ARMGT_CHECK(mem.HasUniqueBacking({kGuestBase + armgt::kPs4PageSize, 4}));
    ARMGT_CHECK(!mem.HasUniqueBacking({adjacent - 4, 8}));
    {
        // A renderer write through a second VA must invalidate descriptor snapshots
        // and notify any direct GPU reader registered on the first VA.
        auto cursor = mem.RendererWriteSequence();
        const auto before = cursor;
        std::vector<armgt::GuestMemoryRange> notified, changes;
        mem.SetBeforeRendererWrite([&](auto range) { notified.push_back(range); });
        const std::uint32_t value = 0x3f800000;
        ARMGT_CHECK(mem.WriteDirect(adjacent + 20, &value, sizeof(value)));
        mem.SetBeforeRendererWrite({});
        ARMGT_CHECK(mem.WrittenSince(before, {kGuestBase + 20, 4}));
        ARMGT_CHECK(!mem.WrittenSince(before, {kGuestBase + 24, 4}));
        ARMGT_CHECK(mem.RendererWritesSince(cursor, changes));
        const auto contains_views = [&](const auto& ranges) {
            return ranges.size() == 2 && ranges[0].address == adjacent + 20 && ranges[0].size == 4 &&
                ranges[1].address == kGuestBase + 20 && ranges[1].size == 4;
        };
        ARMGT_CHECK(contains_views(notified) && contains_views(changes));
    }
    {
        constexpr std::uint64_t value = 0x8931c47e154072a6ull;
        mem.MarkGpuWritten(kGuestBase + 16, 16);
        const auto cursor = mem.RendererWriteSequence();
        ARMGT_CHECK(mem.PublishFence(adjacent + 20, value, 8));
        std::uint64_t observed = 0;
        ARMGT_CHECK(mem.ReadNonFaulting(kGuestBase + 20, &observed, sizeof(observed)) && observed == value);
        ARMGT_CHECK(mem.WrittenSince(cursor, {kGuestBase + 20, 8}));
        ARMGT_CHECK(!mem.IsSubresourceGpuWritten(kGuestBase + 20, 8));
        ARMGT_CHECK(mem.IsRangeFullyGpuWritten(kGuestBase + 16, 4));
        ARMGT_CHECK(mem.IsRangeFullyGpuWritten(kGuestBase + 28, 4));
        mem.ClearSubresourceGpuWritten(kGuestBase + 16, 16);
        // The last dword of a view is valid, but the following qword crosses a hole.
        const auto tail = adjacent + armgt::kPs4PageSize - 4;
        ARMGT_CHECK(mem.PublishFence(tail, value, 4));
        ARMGT_CHECK(!mem.PublishFence(tail, 0, 8));
        std::uint32_t last = 0;
        ARMGT_CHECK(mem.ReadNonFaulting(tail, &last, 4) && last == std::uint32_t(value));
        std::array<std::uint32_t, 2> sparse{0, UINT32_MAX};
        std::vector<armgt::GuestMemoryRange> resident;
        ARMGT_CHECK(mem.ReadSparseCpuBuffer(tail, std::as_writable_bytes(std::span{sparse}), resident));
        ARMGT_CHECK(sparse[0] == last && sparse[1] == 0);
        ARMGT_CHECK(resident.size() == 1 && resident.front().address == tail && resident.front().size == 4);
        mem.MarkGpuWritten(tail, 4);
        ARMGT_CHECK(!mem.ReadSparseCpuBuffer(tail, std::as_writable_bytes(std::span{sparse}), resident));
        mem.ClearSubresourceGpuWritten(tail, 4);
    }
    ARMGT_CHECK(mem.UnmapRegion(1) == armgt::Status::Ok);
    ARMGT_CHECK(mem.HasUniqueBacking({kGuestBase + 4, 4}));
    // A view starting at a nonzero file offset aliases only its physical intersection.
    ARMGT_CHECK(mem.MapRegion(1, adjacent, armgt::kPs4PageSize, armgt::kPs4PageSize, 3,
                              backing_path.c_str()) == armgt::Status::Ok);
    {
        const auto edge = kGuestBase + armgt::kPs4PageSize - 4;
        const std::array<std::uint32_t, 2> words{0, 0};
        auto cursor = mem.RendererWriteSequence();
        ARMGT_CHECK(mem.WriteDirect(edge, words.data(), sizeof(words)));
        std::vector<armgt::GuestMemoryRange> changes;
        ARMGT_CHECK(mem.RendererWritesSince(cursor, changes) && changes.size() == 2);
        ARMGT_CHECK(changes[1].address == adjacent && changes[1].size == 4);
        ARMGT_CHECK(mem.UnmapRegion(1) == armgt::Status::Ok);
        ARMGT_CHECK(mem.WrittenSince(cursor, {adjacent, 4}));
        ARMGT_CHECK(mem.HasUniqueBacking({edge, sizeof(words)}));
    }
    ARMGT_CHECK(!mem.ReadNonFaulting(adjacent - 4, readback, sizeof(readback), &has_gpu_write));
    ARMGT_CHECK(mem.MayAlias({adjacent, 4}, {kGuestBase, 4}));

    // 2. Verify 16 KiB GPU-written page tracking (zero self-fault SRT lookup).
    const std::uint64_t page1 = kGuestBase + armgt::kPs4PageSize;
    const std::uint64_t page2 = kGuestBase + armgt::kPs4PageSize * 2;
    mem.MarkGpuWritten(page1 + 0x100, 64);
    ARMGT_CHECK(mem.IsRangeGpuWritten(page1, 16));
    ARMGT_CHECK(!mem.IsRangeGpuWritten(kGuestBase, 16));
    ARMGT_CHECK(!mem.IsRangeGpuWritten(page2, 16));

    ARMGT_CHECK(mem.ReadNonFaulting(page1, readback, sizeof(readback), &has_gpu_write));
    ARMGT_CHECK(has_gpu_write);

    mem.ClearGpuWritten(page1, armgt::kPs4PageSize);
    ARMGT_CHECK(!mem.IsRangeGpuWritten(page1, 16));

    const std::uint32_t value = 0x13572468u;
    const auto bytes = std::as_bytes(std::span{&value, 1});
    const std::array writes{armgt::GuestMemoryWrite{kGuestBase, bytes},
                            armgt::GuestMemoryWrite{page1, bytes}};
    mem.MarkGpuWritten(page1, sizeof(value));
    ARMGT_CHECK(!mem.WriteCpuOwned(writes));
    ARMGT_CHECK(guest_u32[0] == 0xCAFEBABEu);
    mem.ClearGpuWritten(page1, sizeof(value));
    ARMGT_CHECK(mem.WriteCpuOwned(writes));
    ARMGT_CHECK(guest_u32[0] == value && guest_u32[armgt::kPs4PageSize / sizeof(value)] == value);

    constexpr std::size_t small_slice = 4096;
    mem.MarkGpuWritten(page1, 3 * small_slice);
    std::array<std::byte, small_slice> pixels{};
    pixels[0] = std::byte{0xab};
    const std::array subresource{armgt::GuestMemoryWrite{page1 + small_slice, pixels}};
    ARMGT_CHECK(mem.PublishGpuSubresources(subresource));
    ARMGT_CHECK(mem.IsRangeGpuWritten(page1 + small_slice, small_slice));
    ARMGT_CHECK(!mem.IsSubresourceGpuWritten(page1 + small_slice, small_slice));
    ARMGT_CHECK(mem.IsSubresourceGpuWritten(page1, small_slice));
    ARMGT_CHECK(mem.IsSubresourceGpuWritten(page1 + 2 * small_slice, small_slice));
    ARMGT_CHECK(mem.ReadSubresource(page1 + small_slice, readback, sizeof(readback), &has_gpu_write));
    ARMGT_CHECK(!has_gpu_write && readback[0] == 0xabu);
    const std::array image_write{armgt::GuestMemoryWrite{page1 + small_slice, bytes, false, true}};
    ARMGT_CHECK(mem.PublishComputeWrites(image_write));
    ARMGT_CHECK(mem.ReadSubresource(page1 + small_slice, readback, sizeof(readback), &has_gpu_write));
    ARMGT_CHECK(!has_gpu_write && readback[0] == value);
    // DMA crosses from GPU-owned to shared bytes inside the same page.
    const auto dma_start = page1 + small_slice - 2;
    ARMGT_CHECK(mem.PublishDmaWrite({dma_start, bytes}));
    ARMGT_CHECK(mem.IsSubresourceGpuWritten(dma_start - 1, 1));
    ARMGT_CHECK(!mem.IsSubresourceGpuWritten(dma_start, bytes.size()));
    ARMGT_CHECK(mem.IsSubresourceGpuWritten(page1 + 2 * small_slice, 1));
    std::uint32_t dma_value = 0;
    ARMGT_CHECK(mem.ReadSubresource(dma_start, &dma_value, sizeof(dma_value), &has_gpu_write));
    ARMGT_CHECK(!has_gpu_write && dma_value == value);
    ARMGT_CHECK(mem.PublishComputeWrites(image_write));
    const auto word = page1 + 32;
    const std::array covered{armgt::GuestMemoryWrite{word, bytes, true, true}};
    const std::array mixed{covered.front(), armgt::GuestMemoryWrite{adjacent, bytes, true, true}};
    ARMGT_CHECK(!mem.PublishComputeWrites(mixed));
    ARMGT_CHECK(mem.IsSubresourceGpuWritten(word, bytes.size()));
    ARMGT_CHECK(mem.PublishComputeWrites(covered));
    ARMGT_CHECK(mem.ReadSubresource(word, readback, bytes.size(), &has_gpu_write));
    ARMGT_CHECK(!has_gpu_write && readback[0] == value);
    ARMGT_CHECK(mem.IsSubresourceGpuWritten(word - 1, 1) && mem.IsSubresourceGpuWritten(word + bytes.size(), 1));
    // A later readback of the enclosing page must not overwrite the CPU-owned middle slice.
    std::array<std::byte, armgt::kPs4PageSize> stale_page{};
    const std::array stale{armgt::GuestMemoryWrite{page1, stale_page}};
    ARMGT_CHECK(!mem.PublishGpuSubresources(stale) && !mem.PublishGpuPages(stale));
    ARMGT_CHECK(mem.ReadSubresource(page1 + small_slice, readback, sizeof(readback), &has_gpu_write));
    ARMGT_CHECK(!has_gpu_write && readback[0] == value);
    bool updated = false;
    const auto patch = [&](std::span<std::byte> destination) {
        destination[0] = std::byte{0x42};
        updated = true;
        return true;
    };
    ARMGT_CHECK(!mem.TryPublishGpuSlice({page1, 3 * small_slice}, patch) && !updated);
    const auto last_slice = page1 + 2 * small_slice;
    const auto old_padding = guest_u32[(last_slice - kGuestBase) / 4 + 1];
    const auto before_patch = mem.RendererWriteSequence();
    ARMGT_CHECK(mem.TryPublishGpuSlice({last_slice, small_slice}, patch) && updated);
    ARMGT_CHECK(mem.WrittenSince(before_patch, {last_slice, small_slice}));
    ARMGT_CHECK(!mem.IsSubresourceGpuWritten(last_slice, small_slice));
    ARMGT_CHECK(mem.ReadSubresource(last_slice, readback, sizeof(readback), &has_gpu_write));
    ARMGT_CHECK(reinterpret_cast<const std::byte*>(readback)[0] == std::byte{0x42});
    ARMGT_CHECK(readback[1] == old_padding);
    mem.ClearGpuWritten(page1, armgt::kPs4PageSize);

    std::vector<std::byte> restored(armgt::kPs4PageSize, std::byte{0x5c});
    const std::array restored_pages{armgt::GuestMemoryWrite{kGuestBase, restored},
                                    armgt::GuestMemoryWrite{page1, restored}};
    mem.MarkGpuWritten(kGuestBase, restored.size());
    ARMGT_CHECK(!mem.PublishGpuPages(writes) && !mem.PublishGpuPages(restored_pages));
    ARMGT_CHECK(mem.IsRangeGpuWritten(kGuestBase, restored.size()) && guest_u32[0] == value);
    mem.MarkGpuWritten(page1, restored.size());
    ARMGT_CHECK(mem.PublishGpuPages(restored_pages));
    ARMGT_CHECK(!mem.IsRangeGpuWritten(kGuestBase, 2 * restored.size()) && guest_u32[0] == 0x5c5c5c5cu);

    // 2b. Verify GpuDirtyMask word-fill, no-op clear preservation, split-clear rebuild, and WrittenSince scans.
    {
        const std::uint64_t big_base = kGuestBase + 0x100000;
        const std::uint64_t big_size = 512 * 1024; // 8 x 64 KB blocks
        mem.MarkGpuWritten(big_base, big_size);
        ARMGT_CHECK(mem.IsSubresourceGpuWritten(big_base, 64));
        ARMGT_CHECK(mem.IsSubresourceGpuWritten(big_base + big_size - 64, 64));
        ARMGT_CHECK(!mem.IsSubresourceGpuWritten(big_base - 64, 64));
        ARMGT_CHECK(!mem.IsSubresourceGpuWritten(big_base + big_size, 64));
        // Non-overlapping clear must not disturb existing dirty ranges.
        mem.ClearSubresourceGpuWritten(big_base + big_size + 0x10000, 0x10000);
        ARMGT_CHECK(mem.IsSubresourceGpuWritten(big_base + 0x20000, 0x1000));
        // Split clear punches a clean hole in the middle while keeping both sides dirty.
        mem.ClearSubresourceGpuWritten(big_base + 0x20000, 0x20000);
        ARMGT_CHECK(!mem.IsSubresourceGpuWritten(big_base + 0x20000, 0x20000));
        ARMGT_CHECK(mem.IsSubresourceGpuWritten(big_base + 0x10000, 0x10000));
        ARMGT_CHECK(mem.IsSubresourceGpuWritten(big_base + 0x40000, 0x10000));
        // Test WrittenSince reverse-scan (<= 32) and binary-search (> 32) paths.
        const auto seq_start = mem.RendererWriteSequence();
        mem.MarkGpuWritten(big_base + 0x20000, 0x1000);
        ARMGT_CHECK(mem.WrittenSince(seq_start, {big_base + 0x20000, 0x1000}));
        ARMGT_CHECK(!mem.WrittenSince(seq_start, {big_base + 0x24000, 0x1000}));
        for (int i = 0; i < 40; ++i) {
            mem.MarkGpuWritten(big_base + 0x60000 + static_cast<std::uint64_t>(i) * 64, 32);
        }
        ARMGT_CHECK(mem.WrittenSince(seq_start, {big_base + 0x20000, 0x1000}));
        ARMGT_CHECK(mem.WrittenSince(seq_start, {big_base + 0x60000 + 39 * 64, 32}));
        ARMGT_CHECK(!mem.WrittenSince(seq_start, {big_base + 0x24000, 0x1000}));
        mem.ClearSubresourceGpuWritten(big_base, big_size + 0x20000);
        ARMGT_CHECK(!mem.IsSubresourceGpuWritten(big_base, big_size + 0x20000));
    }

    // Shader workers read a shared map while the renderer splits and rejoins
    // ranges. The far range wraps to the same mask bits as the near one.
    {
        armgt::GuestMemoryMap shared;
        shared.SetSingleThreadOwner(true);
        shared.SetAsyncReaders(true);
        ARMGT_CHECK(!shared.SingleThreadOwner());
        constexpr auto base = kGuestBase + 0xffc0;
        constexpr auto far = base + (1ull << 30);
        constexpr unsigned rounds = 256;
        shared.MarkGpuWritten(base, 256);
        shared.MarkGpuWritten(far, 256);
        std::barrier step{4};
        const auto read = [&] {
            for (unsigned i = 0; i < rounds; ++i) {
                step.arrive_and_wait();
                ARMGT_CHECK(shared.IsSubresourceGpuWritten(base, 64));
                ARMGT_CHECK(!shared.IsSubresourceGpuWritten(base + 64, 128));
                ARMGT_CHECK(!shared.IsRangeFullyGpuWritten(base, 256));
                ARMGT_CHECK(shared.IsSubresourceGpuWritten(base + 192, 64));
                ARMGT_CHECK(shared.IsSubresourceGpuWritten(far + 64, 128));
                ARMGT_CHECK(shared.IsRangeFullyGpuWritten(far, 256));
                step.arrive_and_wait();
            }
        };
        std::thread a(read), b(read), c(read);
        for (unsigned i = 0; i < rounds; ++i) {
            shared.ClearSubresourceGpuWritten(base + 64, 128);
            step.arrive_and_wait();
            step.arrive_and_wait();
            shared.MarkGpuWritten(base + 64, 128);
            ARMGT_CHECK(shared.IsRangeFullyGpuWritten(base, 256));
        }
        a.join();
        b.join();
        c.join();
        shared.SetAsyncReaders(false);
        ARMGT_CHECK(shared.SingleThreadOwner());
        shared.ClearSubresourceGpuWritten(base, far + 256 - base);
        ARMGT_CHECK(!shared.IsRangeGpuWritten(far, 256));
    }

    // 3. Verify zero-copy PM4 packet parsing directly out of mapped guest memory.
    std::vector<std::uint32_t> pm4_stream;
    pm4_stream.push_back(MakeType3(armgt::pm4::kItSetShReg, 2));
    pm4_stream.push_back(0x00000010u);
    pm4_stream.push_back(0x12345678u);
    pm4_stream.push_back(MakeType3(armgt::pm4::kItDrawIndexAuto, 2));
    pm4_stream.push_back(3u);
    pm4_stream.push_back(1u);
    pm4_stream.push_back(MakeType3(armgt::pm4::kItDispatchDirect, 4));
    pm4_stream.push_back(8u);
    pm4_stream.push_back(1u);
    pm4_stream.push_back(1u);
    pm4_stream.push_back(1u);
    pm4_stream.push_back(MakeType3(armgt::pm4::kItReleaseMem, 6));
    for (int i = 0; i < 6; ++i) pm4_stream.push_back(0u);

    const std::uint64_t dcb_addr = kGuestBase + 0x8000;
    std::memcpy(static_cast<std::uint8_t*>(guest_view) + 0x8000,
                pm4_stream.data(), pm4_stream.size() * sizeof(std::uint32_t));

    const auto* arm64_dcb = reinterpret_cast<const std::uint32_t*>(
        mem.TranslateConst(dcb_addr, pm4_stream.size() * sizeof(std::uint32_t)));
    ARMGT_CHECK(arm64_dcb != nullptr);

    const auto summary = armgt::pm4::ParseCommandBuffer(arm64_dcb, pm4_stream.size());
    ARMGT_CHECK(summary.packets == 4);
    ARMGT_CHECK(summary.reg_writes == 1);
    ARMGT_CHECK(summary.draws == 1);
    ARMGT_CHECK(summary.dispatches == 1);
    ARMGT_CHECK(summary.eops == 1);
    ARMGT_CHECK(summary.truncated == 0);

    // 3b. Verify MappedAreaEnd TLS MRU cache hits and invalidates across unmap/remap.
    ARMGT_CHECK(mem.MappedAreaEnd(kGuestBase + 0x100, kGuestBase + kRegionSize) == kGuestBase + kRegionSize);
    ARMGT_CHECK(mem.MappedAreaEnd(kGuestBase + 0x4000, kGuestBase + kRegionSize) == kGuestBase + kRegionSize);
    ARMGT_CHECK(mem.MappedAreaEnd(kGuestBase - 1, UINT64_MAX) == 0);
    ARMGT_CHECK(mem.MappedAreaEnd(kGuestBase, kGuestBase + 1) == kGuestBase + 1);
    ARMGT_CHECK(mem.MappedAreaEnd(kGuestBase + kRegionSize - 1, UINT64_MAX) == kGuestBase + kRegionSize);
    ARMGT_CHECK(mem.MappedAreaEnd(kGuestBase + kRegionSize, UINT64_MAX) == 0);
    ARMGT_CHECK(mem.MappedAreaEnd(UINT64_MAX - 1, UINT64_MAX) == 0);
    ARMGT_CHECK(mem.IsValidMapping(kGuestBase + 0x4000, 128));

    mem.UnmapAll();
    ARMGT_CHECK(mem.MappedAreaEnd(kGuestBase + 0x4000, kGuestBase + kRegionSize) == 0);
    ARMGT_CHECK(!mem.IsValidMapping(kGuestBase + 0x4000, 128));
    {
        constexpr auto p = armgt::kPs4PageSize;
        const auto address = [](std::uint64_t page) { return kGuestBase + page * armgt::kPs4PageSize; };
        const auto map = [&](std::uint32_t slot, unsigned va, unsigned offset, unsigned pages = 1) {
            ARMGT_CHECK(mem.MapRegion(slot, address(va), pages * p, offset * p, 3,
                                      backing_path.c_str()) == armgt::Status::Ok);
        };
        // Fill a gap between adjacent regions, then reuse the slot elsewhere.
        map(9, 2, 2);
        map(7, 0, 0);
        ARMGT_CHECK(mem.MappedAreaEnd(address(0), address(4)) == address(1));
        map(8, 1, 1);
        ARMGT_CHECK(mem.MappedAreaEnd(address(0), address(4)) == address(3));
        ARMGT_CHECK(mem.UnmapRegion(8) == armgt::Status::Ok);
        ARMGT_CHECK(mem.MappedAreaEnd(address(0), address(4)) == address(1));
        ARMGT_CHECK(mem.MayAlias({address(0), 4}, {address(1), 4}));
        map(8, 1, 1);
        map(8, 4, 4);
        ARMGT_CHECK(!mem.IsValidMapping(address(1), 4));
        ARMGT_CHECK(mem.IsValidMapping(address(4), 4));
        ARMGT_CHECK(!mem.HasFileAliases());

        // A nested file range hides an overlap with a non-adjacent predecessor.
        map(11, 16, 5, 8);
        map(12, 24, 6);
        map(13, 25, 12);
        ARMGT_CHECK(mem.RangeMayFileAlias(address(25), p));
        ARMGT_CHECK(mem.MayAlias({address(23), p}, {address(25), p}));
        map(14, 26, 13);
        ARMGT_CHECK(mem.MappedAreaEnd(address(16), address(30)) == address(27));
        ARMGT_CHECK(!mem.RangeMayFileAlias(address(26), p));
        ARMGT_CHECK(mem.UnmapRegion(14) == armgt::Status::Ok);
        ARMGT_CHECK(mem.UnmapRegion(12) == armgt::Status::Ok);
        ARMGT_CHECK(mem.RangeMayFileAlias(address(25), p));
        ARMGT_CHECK(mem.UnmapRegion(13) == armgt::Status::Ok);
        ARMGT_CHECK(!mem.HasFileAliases());
        mem.UnmapAll();
        ARMGT_CHECK(mem.UnmapRegion(11) == armgt::Status::NotMapped);
    }
    ::munmap(guest_view, kRegionSize);
    ::close(fd);
    ::unlink(backing_path.c_str());

    std::printf("[PASS] test_guest_memory_map: zero-copy UMA, GPU dirty bitmap, and PM4 scanner verified\n");
    return 0;
}
