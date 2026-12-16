#include "aot_target_index.hpp"
#include "test_check.hpp"

#include <algorithm>
#include <vector>

namespace {
void a() {}
void b() {}
void hook() {}
struct Entry {
    uint64_t pc;
    void (*function)();
};
using Index = armgt::aot::TargetIndex<Entry>;
} // namespace

int main() {
    constexpr uint64_t base = 1ull << 40;
    // Both sides of a word and page boundary, consecutive and sparse
    // targets, a missing page, and addresses outside the directory.
    std::vector<Entry> entries;
    for (uint64_t pc = base; pc < base + 4 * 65536; ++pc) {
        if ((pc - base) / 65536 == 2) continue;
        if ((pc & 31) < 3 || (pc & 31) == 31 || pc % 17 == 0)
            entries.push_back({pc, (pc & 1) ? a : b});
    }
    const Index index(entries);
    auto next = entries.begin();
    for (uint64_t pc = base - 1; pc <= base + 4 * 65536; ++pc) {
        auto expected = next != entries.end() && next->pc == pc ? (next++)->function : nullptr;
        ARMGT_CHECK(index.lookup(pc) == expected);
    }
    ARMGT_CHECK(next == entries.end());
    ARMGT_CHECK(index.lookup(UINT64_MAX) == nullptr);
    ARMGT_CHECK(index.lookup(0) == nullptr);

    for (bool reverse : {false, true}) {
        if (reverse) std::reverse(entries.begin(), entries.end());
        Index hooks(entries);
        ARMGT_CHECK(hooks.replace(base + 31, hook) == a);
        ARMGT_CHECK(hooks.replace(base, hook) == b);
        ARMGT_CHECK(hooks.replace(base + 31, b) == hook);
        ARMGT_CHECK(hooks.replace(base + 2 * 65536, hook) == nullptr);
        ARMGT_CHECK(hooks.lookup(base + 2 * 65536) == nullptr);
        for (auto e : entries) {
            const auto expected = e.pc == base ? hook : e.pc == base + 31 ? b : e.function;
            ARMGT_CHECK(hooks.lookup(e.pc) == expected);
        }
    }
    const Entry wide[]{{3, a}, {UINT64_MAX, b}};
    Index sparse(wide);
    ARMGT_CHECK(sparse.lookup(3) == a && sparse.lookup(UINT64_MAX) == b);
    ARMGT_CHECK(sparse.lookup(4) == nullptr);
    ARMGT_CHECK(Index({}).lookup(0) == nullptr);
}
