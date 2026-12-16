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
    std::puts("[PASS] test_aot_direct_output");
}
