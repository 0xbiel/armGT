#include "metal_direct_buffers.h"
#include "test_check.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unistd.h>

namespace {
using namespace armgt;
using namespace armgt::direct;
using U = std::uint32_t;
using Address = std::uint64_t;
using Kind = MetalTessellationResourceKind;
constexpr Address root = 0x120000000ull;
constexpr Address data = root + kPs4PageSize;
constexpr U length = 12 * kPs4PageSize;
constexpr U limit = 2 * length;

FragmentInfo PixelViewProgram() {
    FragmentInfo info{};
    info.outputs = 1;
    info.uses_parameters = true;
    Resource constants{ResourceKind::RootMemory, 2};
    constants.words[0] = {WordSource::UserSGPR, 0};
    constants.words[1] = {WordSource::UserSGPR, 1};
    constants.min_bytes = 32;
    info.bindings.push_back({constants, 5, {}});
    for (U i = 0; i < 2; ++i) {
        Resource raw{ResourceKind::Buffer, 4};
        raw.dynamic = true;
        for (U j = 0; j < 4; ++j) raw.words[j] = {WordSource::RootWord, 4 * i + j, 0};
        info.bindings.push_back({raw, i + 1, {}});
    }
    return info;
}
} // namespace

int main() {
    GuestMemoryMap map;
    auto file = (std::filesystem::temp_directory_path() / "armgt_pixel_views_XXXXXX").string();
    const int fd = ::mkstemp(file.data());
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, kPs4PageSize + length) == 0);
    ARMGT_CHECK(map.MapRegion(0, root, kPs4PageSize + length, 0, 3, file.c_str(), false) == Status::Ok);
    ::close(fd);
    auto entry = PixelViewProgram();
    std::array<MetalTessellationBinding, 4> rows{{
        {Kind::StorageBuffer, 0, 1, 1, {}, 1},
        {Kind::UniformBuffer, 0, MetalDirectFragment::kParametersBinding, 0, {}, 1},
        {Kind::StorageBuffer, 0, 2, 2, {}, 1},
        {Kind::StorageBuffer, 0, 0, 5, {}, 1}
    }};
    MetalGuestGraphicsProgram ps{};
    ps.words[3] = 2u << 1;
    ps.words[4] = U(root);
    ps.words[5] = U(root >> 32);
    std::array<U, 8> desc{U(data), U(data >> 32) | (32u << 16), length / 32, 0};
    const auto write = [&] { ARMGT_CHECK(map.WriteDirect(root, desc.data(), sizeof(desc))); };
    write();
    bool allow = true, mutate = false;
    std::size_t copied = 0;
    Address checked = 0;
    const MetalShaderInputMemory memory{map, [&](Address base, std::span<std::byte> bytes) {
        ARMGT_CHECK(bytes.size() <= 64);
        copied += bytes.size();
        bool gpu = false;
        return map.ReadSubresource(base, bytes.data(), bytes.size(), &gpu) && !gpu;
    }};
    const auto ready = [&](GuestMemoryRange range) {
        if (range.address >= data) {
            checked = range.size;
            if (mutate) write();
            return allow;
        }
        return true;
    };
    metal::DirectPixelTrace trace;
    metal::DirectPixelOptions options;
    const auto capture = [&](U maximum = limit, U copies = 3) {
        metal::DirectBufferBudget budget{2048, copies};
        return metal::CaptureDirectBuffers(memory, ps, entry, rows, budget, ready, maximum, &trace, options);
    };
    ARMGT_CHECK(!capture(0) && trace.size == 1);
    ARMGT_CHECK(!capture(length - 4) && trace.size == 2);
    copied = 0;
    auto first = capture();
    ARMGT_CHECK(first && first->Stable(map) && checked == length && copied == 64);
    ARMGT_CHECK(first->views.size() == rows.size() && first->views[0].address == data &&
                first->views[0].size == length && !first->slices[0].length && first->bytes.size() == 800);
    ARMGT_CHECK(first->slices[2].length == 4 && first->slices[3].length == 32);
    Parameters args{};
    std::memcpy(&args, first->bytes.data() + first->slices[1].offset, sizeof(args));
    ARMGT_CHECK(args.bytes[1] == length && args.stride[1] == 32 && !args.bytes[2] && args.bytes[5] == 32);
    ARMGT_CHECK(!capture(limit, 2) && trace.budget == 1);
    allow = false;
    ARMGT_CHECK(!capture() && trace.pending == 1);
    allow = true;
    mutate = true;
    ARMGT_CHECK(!capture() && trace.stale == 1 && !first->Stable(map));
    mutate = false;
    map.MarkGpuWritten(data + length - 4, 4);
    ARMGT_CHECK(!capture() && trace.gpu == 1);
    map.ClearGpuWritten(data + length - 4, 4);
    desc[0] += 32;
    write();
    ARMGT_CHECK(!capture() && trace.clipped == 1);
    --desc[2];
    write();
    const auto rebound = capture();
    ARMGT_CHECK(rebound && rebound->views[0].address == data + 32 && rebound->views[0].size == length - 32 &&
                first->views[0].address == data);

    // Empty V# metadata survives SRT materialization with nonzero stride.
    // Rebinding between draws must not reuse the dummy or a stale view.
    entry.bindings[1].checked_raw_only = true;
    entry.bindings[1].resource.min_bytes = 64;
    desc = {0, 64u << 16, 0, 0x20027204u};
    write();
    ARMGT_CHECK(!capture());
    options.checked_empty = true;
    const auto empty = capture();
    ARMGT_CHECK(empty && empty->views.empty() && trace.empty == 1);
    ARMGT_CHECK(empty->slices[0].length == 4);
    U dummy = ~0u;
    std::memcpy(&dummy, empty->bytes.data() + empty->slices[0].offset, sizeof(dummy));
    std::memcpy(&args, empty->bytes.data() + empty->slices[1].offset, sizeof(args));
    ARMGT_CHECK(!dummy && !args.bytes[1] && args.stride[1] == 64);
    desc[2] = 1;
    write();
    ARMGT_CHECK(!capture() && trace.null_address == 1);
    desc = {U(data), U(data >> 32) | (64u << 16), length / 64, 0x20027204u};
    write();
    const auto live = capture();
    ARMGT_CHECK(live && live->views[0].address == data && live->views[0].size == length);
    std::memcpy(&args, live->bytes.data() + live->slices[1].offset, sizeof(args));
    ARMGT_CHECK(args.bytes[1] == length && args.stride[1] == 64);
    desc = {U(data), U(data >> 32), ~0u, 0x2000c004u};
    write();
    ARMGT_CHECK(!capture() && trace.open_ended == 1);
    {
        auto& raw = entry.bindings[1];
        options.bounded_open_ended = true;
        ARMGT_CHECK(!capture(limit, 4) && trace.open_ended == 2 && trace.rejected_dynamic == 2);
        raw.resource.dynamic = false;
        options.bounded_open_ended = false;
        ARMGT_CHECK(!capture(limit, 4) && trace.open_ended == 3 && trace.rejected_dynamic == 2);
        options.bounded_open_ended = true;
        U marker = 73;
        ARMGT_CHECK(map.WriteDirect(data + 60, &marker, sizeof(marker)));
        copied = checked = 0;
        const auto prefix = capture(0, 4);
        ARMGT_CHECK(prefix && prefix->views.empty() && trace.bounded_open_ended == 1);
        ARMGT_CHECK(prefix->slices[0].length == 64 && checked == 64 && copied == 128);
        std::memcpy(&args, prefix->bytes.data() + prefix->slices[1].offset, sizeof(args));
        ARMGT_CHECK(args.bytes[1] == 64 && !args.stride[1]);
        marker = 91;
        ARMGT_CHECK(map.WriteDirect(data + 60, &marker, sizeof(marker)));
        std::memcpy(&marker, prefix->bytes.data() + prefix->slices[0].offset + 60, sizeof(marker));
        ARMGT_CHECK(marker == 73 && !prefix->Stable(map));
        ARMGT_CHECK(!capture(0, 3)); // descriptor read, upload allocation and two immutable data copies
        allow = false;
        ARMGT_CHECK(!capture(limit, 4));
        allow = true;
        mutate = true;
        ARMGT_CHECK(!capture(limit, 4));
        mutate = false;
        ARMGT_CHECK(trace.bounded_open_ended == 1);

        // Exactly 64 bytes at the end of the mapping are sufficient, 60
        // are not. A finite descriptor must still fit in its entirety.
        desc[0] = U(data + length - 64);
        write();
        ARMGT_CHECK(capture(limit, 4));
        desc[0] += 4;
        write();
        ARMGT_CHECK(!capture(limit, 4));
        desc[0] = U(data);
        desc[2] = length + 4;
        write();
        ARMGT_CHECK(!capture(limit, 4));
        desc[2] = ~0u;
        write();
        raw.resource.dynamic = true;
        raw.index_only = true;
        ARMGT_CHECK(capture(0, 4));
        raw.resource.min_bytes = 65540;
        ARMGT_CHECK(!capture(0) && !capture(65536));
        const auto bounded_view = capture();
        ARMGT_CHECK(bounded_view && bounded_view->views[0].address == data &&
                    bounded_view->views[0].size == 65540 && !bounded_view->slices[0].length);
        ARMGT_CHECK(trace.bounded_open_ended == 4);
        raw.index_only = false;
        options.bounded_open_ended = false;
    }
    options.checked_empty = false;
    entry.bindings[1].checked_raw_only = false;
    entry.bindings[1].resource.min_bytes = 0;

    // Two separately legal 64 KiB snapshots would overflow the per-draw copy cap.
    desc = {U(data), U(data >> 32), 65536, 0, U(data + 65536), U(data >> 32), 65536, 0};
    write();
    ARMGT_CHECK(!capture(0));
    const auto aggregate = capture();
    ARMGT_CHECK(aggregate && aggregate->views[0].size == 65536 && aggregate->views[2].size == 65536 &&
                aggregate->slices[3].length == 32);

    // The root can appear after its inline V# in the reflected order.
    // Bind the same immutable slice twice, observing one root snapshot.
    entry.bindings[0].resource.dynamic = true;
    entry.bindings[0].resource.min_bytes = 64;
    entry.root_bound = RootBound{0, 0, 60, 64, 64};
    auto& alias = entry.bindings[1];
    alias.checked_raw_only = alias.root_alias = true;
    alias.resource.min_bytes = 64;
    alias.resource.words[0] = {WordSource::UserSGPR, 0};
    alias.resource.words[1] = {WordSource::UserSGPR, 1};
    alias.resource.words[2] = {WordSource::Constant, ~0u};
    alias.resource.words[3] = {WordSource::Constant, 0x2000c004u};
    desc = {};
    write();
    U count = 1;
    ARMGT_CHECK(map.WriteDirect(root + 60, &count, 4));
    ARMGT_CHECK(!capture());
    options.root_alias = true;
    copied = 0;
    const auto shared = capture(0);
    ARMGT_CHECK(shared && trace.aliased == 1 && shared->views.empty() && copied == 80);
    ARMGT_CHECK(shared->slices[0].length == 64 && shared->slices[0].offset == shared->slices[3].offset);
    std::memcpy(&args, shared->bytes.data() + shared->slices[1].offset, sizeof(args));
    ARMGT_CHECK(args.bytes[1] == 64 && !args.stride[1] && args.bytes[5] == 64);
    count = 2;
    ARMGT_CHECK(map.WriteDirect(root + 60, &count, 4));
    ARMGT_CHECK(!capture() && trace.root == 1 && !shared->Stable(map));
    std::memcpy(&count, shared->bytes.data() + shared->slices[0].offset + 60, 4);
    ARMGT_CHECK(count == 1);
    count = 0;
    ARMGT_CHECK(map.WriteDirect(root + 60, &count, 4));
    ARMGT_CHECK(capture());
    // The paired proof must initialize a candidate in the first iteration.
    // It requires both opt-ins and checks a fresh nonzero count on each draw.
    entry.root_bound->nonempty_alias = true;
    options.bounded_open_ended = true;
    ARMGT_CHECK(!capture());
    entry.root_bound->empty_pair_safe = true;
    const auto empty_pair = capture();
    ARMGT_CHECK(empty_pair && empty_pair->slices[0].offset == empty_pair->slices[3].offset);
    entry.root_bound->empty_pair_safe = false;
    count = 1;
    ARMGT_CHECK(map.WriteDirect(root + 60, &count, 4));
    const auto paired = capture();
    ARMGT_CHECK(paired && paired->slices[0].offset == paired->slices[3].offset);
    // A descriptor inside the paired root shares the single immutable
    // transfer. Both views must validate the count from exactly those bytes.
    options.batch_adjacent_words = true;
    copied = 0;
    const auto merged = capture(0, 2);
    ARMGT_CHECK(merged && copied == 64 && merged->slices[0].length == 64 &&
                merged->slices[0].offset == merged->slices[3].offset);
    ARMGT_CHECK(!capture(0, 1));
    count = 0;
    ARMGT_CHECK(map.WriteDirect(root + 60, &count, 4));
    ARMGT_CHECK(!capture() && !merged->Stable(map));
    std::memcpy(&count, merged->bytes.data() + merged->slices[0].offset + 60, 4);
    ARMGT_CHECK(count == 1 && map.WriteDirect(root + 60, &count, 4));
    options.batch_adjacent_words = false;
    options.bounded_open_ended = false;
    ARMGT_CHECK(!capture());
    options.bounded_open_ended = true;
    count = 2;
    ARMGT_CHECK(map.WriteDirect(root + 60, &count, 4));
    ARMGT_CHECK(!capture());
    std::memcpy(&count, paired->bytes.data() + paired->slices[0].offset + 60, 4);
    ARMGT_CHECK(count == 1);
    ARMGT_CHECK(map.WriteDirect(root + 60, &count, 4));
    options.bounded_open_ended = false;
    entry.root_bound->nonempty_alias = false;
    alias.resource.words[3].value ^= 1u;
    ARMGT_CHECK(!capture());
    alias.resource.words[3].value ^= 1u;
    alias.root_alias = false;
    ARMGT_CHECK(!capture());
    entry = PixelViewProgram();
    options.root_alias = false;
    trace = {};

    // A valid view must never bypass the count proof on the immutable root.
    entry.bindings[0].resource.dynamic = true;
    entry.root_bound = RootBound{0, 0, 28, 4, 4};
    desc = {U(data), U(data >> 32), length, 0, U(data), U(data >> 32), 16, 9};
    write();
    ARMGT_CHECK(!capture(limit, 4) && trace.root == 1);
    desc[7] = 8;
    write();
    ARMGT_CHECK(capture(limit, 4));
    desc[2] = 16;
    write();
    const auto off = capture(0, 5), on = capture(limit, 5);
    ARMGT_CHECK(off && on && off->views.empty() && on->views.empty() && off->bytes == on->bytes);
    desc[2] = length;
    write();
    const auto before = capture(limit, 4);
    ARMGT_CHECK(before);
    ARMGT_CHECK(map.MapRegion(1, root + 4 * length, kPs4PageSize, length, 3,
                              file.c_str(), false) == Status::Ok);
    ARMGT_CHECK(!before->Stable(map) && !capture(limit, 4) && trace.backing == 1);
    ::unlink(file.c_str());
    std::puts("[PASS] test_metal_direct_pixel_views");
}
