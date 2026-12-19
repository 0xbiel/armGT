#include "aot_direct_output.hpp"
#include "armgt/native_memory_backing.hpp"
#include "test_check.hpp"

#include <cstdlib>
#include <set>
#include <sys/mman.h>

namespace {
using armgt::aot::DirectMemory;
constexpr auto page = DirectMemory::page;
constexpr auto pool = 8 * page;
std::vector<armgt::aot::SegmentBacking> segments;
std::set<uint64_t> watched;
DirectMemory* current{};
unsigned requests{}, lifted{};
bool refused{}, consume{};

void watch(uint64_t address, int protection = PROT_READ) {
    ARMGT_CHECK(!mprotect(reinterpret_cast<void*>(address), page, protection));
    watched.insert(address);
}
}

namespace armgt::aot {
// The actual allocator sees the host page protections. Only the renderer
// notification is mocked. A fault can race another allocation.
std::span<const SegmentBacking> active_segment_backings() { return segments; }

bool prepare_guest_memory_access(const void* ptr, size_t size, bool write) {
    ARMGT_CHECK(write && size == sizeof(uint64_t));
    ++requests;
    const auto address = reinterpret_cast<uint64_t>(ptr) & ~(page - 1);
    if (!watched.contains(address)) return false;
    if (refused) return true; // simulate a page becoming protected again
    if (consume) {
        uint64_t offset = 0;
        ARMGT_CHECK(!current->allocate(7 * page, pool, page, 0, 0, &offset) && offset == 7 * page);
    }
    ARMGT_CHECK(!mprotect(reinterpret_cast<void*>(address), page, PROT_READ | PROT_WRITE));
    watched.erase(address);
    ++lifted;
    return true;
}
} // namespace armgt::aot

int main() {
    using namespace armgt::aot;
    unsetenv(armgt::kNativeDirectFdEnv);
    DirectMemory memory(pool);
    current = &memory;
    uint64_t offset = 0, bytes = 0, base = 0;
    ARMGT_CHECK(!allocate_guest_direct(memory, 0, pool, 2 * page, 0, 0, &offset));
    ARMGT_CHECK(!memory.map(&base, 2 * page, 0x33, 0, offset, page));
    auto* a = reinterpret_cast<uint64_t*>(base);
    auto* b = reinterpret_cast<uint64_t*>(base + page);
    ARMGT_CHECK(!requests);
    watch(base);
    ARMGT_CHECK(!allocate_guest_direct(memory, 0, pool, page, 0, 3, a));
    ARMGT_CHECK(*a == 2 * page && requests == 1 && lifted == 1);
    watch(base, PROT_NONE);
    watch(base + page);
    ARMGT_CHECK(!query_guest_direct(memory, 0, pool, page, a, b));
    ARMGT_CHECK(*a == 3 * page && *b == 5 * page && lifted == 3);
    watch(base);
    ARMGT_CHECK(!query_guest_direct(memory, 0, pool, page, a, a + 1));
    ARMGT_CHECK(*a == 3 * page && a[1] == 5 * page && lifted == 4);
    watch(base + page);
    ARMGT_CHECK(!query_guest_direct(memory, 0, pool, page, &offset, b));
    ARMGT_CHECK(offset == 3 * page && *b == 5 * page && lifted == 5);

    // Never elevate guest RO, GPU-only, reservation, hole or overflowing output.
    watch(base);
    watch(base + page);
    auto before = requests;
    ARMGT_CHECK(!memory.protect(base + page, page, 1));
    ARMGT_CHECK(query_guest_direct(memory, 0, pool, 0, a, b) == EFAULT);
    ARMGT_CHECK(allocate_guest_direct(memory, 0, pool, page, 0, 3, b) == EFAULT);
    auto* split = reinterpret_cast<uint64_t*>(base + page - 4);
    ARMGT_CHECK(allocate_guest_direct(memory, 0, pool, page, 0, 3, split) == EFAULT);
    ARMGT_CHECK(!memory.protect(base + page, page, 0x30));
    ARMGT_CHECK(query_guest_direct(memory, 0, pool, 0, &offset, b) == EFAULT);
    uint64_t reservation = 0;
    ARMGT_CHECK(!memory.reserve(&reservation, page, 0, page));
    auto* hole = reinterpret_cast<uint64_t*>(reservation);
    ARMGT_CHECK(query_guest_direct(memory, 0, pool, 0, hole, &bytes) == EFAULT);
    ARMGT_CHECK(!memory.unmap(reservation, page));
    ARMGT_CHECK(query_guest_direct(memory, 0, pool, 0, hole, &bytes) == EFAULT);
    ARMGT_CHECK(query_guest_direct(memory, 0, pool, 0, reinterpret_cast<uint64_t*>(UINT64_MAX - 2), &bytes)
                == EFAULT);
    ARMGT_CHECK(requests == before);

    // Temporary protections that the renderer does not own remain intact.
    watched.erase(base);
    ARMGT_CHECK(allocate_guest_direct(memory, 0, pool, page, 0, 0, a) == EFAULT);
    ARMGT_CHECK(requests == before + 1 && !accessible(a, sizeof(*a), VM_PROT_WRITE));
    watch(base);
    refused = true;
    ARMGT_CHECK(allocate_guest_direct(memory, 0, pool, page, 0, 0, a) == EFAULT);
    ARMGT_CHECK(requests == before + 2);
    refused = false;
    // The retry uses a new allocator search and never reserves a stale hole.
    consume = true;
    ARMGT_CHECK(allocate_guest_direct(memory, 7 * page, pool, page, 0, 0, a) == EAGAIN);
    consume = false;
    ARMGT_CHECK(*a == 3 * page && requests == before + 3);
    ARMGT_CHECK(!query_guest_direct(memory, 0, pool, 0, &offset, &bytes));
    ARMGT_CHECK(offset == 3 * page && bytes == 4 * page);
    ARMGT_CHECK(allocate_guest_direct(memory, 0, pool, pool, 0, 0, a) == EAGAIN);
    ARMGT_CHECK(allocate_guest_direct(memory, 0, pool, 1, 0, 0, b) == EINVAL);
    ARMGT_CHECK(query_guest_direct(memory, 0, pool, 0, nullptr, b) == EINVAL);
    ARMGT_CHECK(requests == before + 3);

    // A writable ELF data segment can hold a result, a read-only segment cannot.
    void* data = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    ARMGT_CHECK(data != MAP_FAILED);
    auto* word = static_cast<uint64_t*>(data);
    auto addr = reinterpret_cast<uint64_t>(data);
    segments.push_back({addr, page, 0, 1, {}});
    watch(addr);
    before = requests;
    ARMGT_CHECK(query_guest_direct(memory, 0, pool, 0, word, &bytes) == EFAULT);
    ARMGT_CHECK(requests == before);
    segments.front().prot_flags = 3;
    ARMGT_CHECK(!query_guest_direct(memory, 0, pool, 0, word, &bytes));
    ARMGT_CHECK(*word == 3 * page && bytes == 4 * page && requests == before + 1);
    ARMGT_CHECK(!munmap(data, page));
    segments.clear();
    ARMGT_CHECK(!memory.release(0, pool, false));
    ARMGT_CHECK(!query_guest_direct(memory, 0, pool, 0, &offset, &bytes) && !offset && bytes == pool);

    // Sparse unmap (GT7 PRT teardown pattern): unmapping a virtual aperture that
    // contains unmapped holes must succeed, unmap all resident subranges, avoid
    // touching unrelated host memory in a hole, and allow non-aliased remapping
    // back to the original virtual address so VirtualQuery+CheckedRelease frees it.
    {
        DirectMemory prt(pool);
        uint64_t phys = 0, orig_va = 0, tex_va = 0;
        ARMGT_CHECK(!prt.allocate(0, pool, 4 * page, page, 3, &phys));
        ARMGT_CHECK(!prt.map(&orig_va, 4 * page, 0x33, 0, phys, page));
        ARMGT_CHECK(!prt.unmap(orig_va, 4 * page));
        ARMGT_CHECK(!prt.reserve(&tex_va, 6 * page, 0, page));
        // Evict middle pages from the reservation to create real unmapped holes.
        ARMGT_CHECK(!prt.unmap(tex_va + page, page));
        ARMGT_CHECK(!prt.unmap(tex_va + 3 * page, 2 * page));
        // Place a live host mapping inside the unmapped hole [tex_va+3p, tex_va+4p).
        void* host_hole = mmap(reinterpret_cast<void*>(tex_va + 3 * page), page,
                               PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0);
        ARMGT_CHECK(host_hole == reinterpret_cast<void*>(tex_va + 3 * page));
        *static_cast<uint64_t*>(host_hole) = 0xdeadbeefcafebabeULL;
        // Map two non-contiguous PRT pages into the sparse aperture.
        uint64_t p0 = tex_va, p2 = tex_va + 2 * page, p5 = tex_va + 5 * page;
        ARMGT_CHECK(!prt.map(&p0, page, 0x12, 0x10, phys, page));
        ARMGT_CHECK(!prt.map(&p2, page, 0x12, 0x10, phys + page, page));
        ARMGT_CHECK(!prt.map(&p5, page, 0x12, 0x10, phys + 2 * page, page));
        // Remapping orig_va before unmapping the sparse PRT aperture fails with EBUSY.
        uint64_t remap = orig_va;
        ARMGT_CHECK(prt.map(&remap, 4 * page, 0x33, 0x90, phys, page) == EBUSY);
        // Track observer notifications: only actual mapped spans, never holes or reservations.
        using Span = std::pair<uint64_t, uint64_t>;
        std::vector<Span> unmapped_spans;
        prt.set_observers({}, [&](uint64_t a, uint64_t len) { unmapped_spans.emplace_back(a, len); });
        // Unmap the entire 6-page sparse PRT aperture in one call (like GT7 0x1000271b66a).
        ARMGT_CHECK(!prt.unmap(tex_va, 6 * page));
        ARMGT_CHECK(unmapped_spans.size() == 3);
        ARMGT_CHECK(unmapped_spans[0] == Span(tex_va, page));
        ARMGT_CHECK(unmapped_spans[1] == Span(tex_va + 2 * page, page));
        ARMGT_CHECK(unmapped_spans[2] == Span(tex_va + 5 * page, page));
        // Host mapping in the hole must remain untouched!
        ARMGT_CHECK(*static_cast<uint64_t*>(host_hole) == 0xdeadbeefcafebabeULL);
        ARMGT_CHECK(!munmap(host_hole, page));
        // Re-unmapping an already-empty range is a no-op returning 0.
        unmapped_spans.clear();
        ARMGT_CHECK(!prt.unmap(tex_va, 6 * page));
        ARMGT_CHECK(unmapped_spans.empty());
        // Now remapping orig_va with MAP_FIXED|MAP_NOOVERWRITE succeeds without EBUSY,
        // and VirtualQuery + CheckedRelease frees all 4 physical pages cleanly!
        remap = orig_va;
        ARMGT_CHECK(!prt.map(&remap, 4 * page, 0x33, 0x90, phys, page));
        DirectMemory::VirtualQueryInfo q{};
        ARMGT_CHECK(prt.query_virtual(orig_va, true, q) && q.start == orig_va && q.end == orig_va + 4 * page);
        ARMGT_CHECK(!prt.release(q.offset, q.end - q.start, true));
        uint64_t avail_off = 0, avail_bytes = 0;
        ARMGT_CHECK(!prt.query_available(0, pool, page, &avail_off, &avail_bytes) && avail_bytes == pool);
        prt.set_observers({}, {});
    }
    std::puts("[PASS] test_aot_direct_output");
}
