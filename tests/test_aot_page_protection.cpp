#include "aot_page_protection.hpp"
#include "test_check.hpp"

#include <map>
#include <random>
#include <utility>
#include <vector>

namespace {
constexpr uint64_t P = 16384;
struct Region {
    uint64_t guest_vaddr;
    uint64_t size_bytes;
};
using Regions = std::map<uint64_t, Region>;
using Run = std::pair<uint64_t, uint64_t>;

struct Probe {
    std::vector<uint64_t> pages;
    std::vector<Run> calls;
    Probe(const Regions& regions, uint64_t addr, uint64_t size, uint64_t fail = 0) {
        armgt::aot::ProtectBackedPages<P>(regions, addr, size,
            [&](uint64_t p, uint64_t len) {
                calls.emplace_back(p, len);
                return fail < p || fail - p >= len;
            },
            [&](uint64_t p) { pages.push_back(p); });
    }
};
}

int main() {
    Regions regions{{P, {P, P}}, {2*P, {2*P, 3*P}}, {6*P, {6*P, 2*P}}, {9*P, {9*P, 2*P}}};
    Probe adjacent(regions, P + 11, 6*P);
    const std::vector<Run> spans{{P, 4*P}, {6*P, 2*P}};
    ARMGT_CHECK(adjacent.calls == spans);
    Probe failed(regions, P, 9*P, 3*P);
    const std::vector<uint64_t> expected{P, 2*P, 4*P, 6*P, 7*P, 9*P};
    ARMGT_CHECK(failed.pages == expected);
    ARMGT_CHECK(failed.calls.size() == 7);
    Probe single(regions, 6*P+5, 1, 6*P);
    ARMGT_CHECK(single.calls.size() == 1 && single.pages.empty());
    ARMGT_CHECK(Probe(regions, 0, P*6).calls.empty());
    ARMGT_CHECK(Probe(regions, P, 0).calls.empty());
    ARMGT_CHECK(Probe(regions, P, UINT64_MAX).calls.empty());
    ARMGT_CHECK(Probe({}, P, P).calls.empty());

    std::mt19937 gen(78164);
    for (unsigned i = 0; i < 2048; ++i) {
        Regions pieces;
        for (uint64_t base = P; base < 200*P;) {
            const uint64_t size = (gen() % 24 + 1) * (P/4);
            pieces.emplace(base, Region{base, size});
            base += size + (gen()%5) * (P/4);
        }
        const uint64_t addr = gen() % (230*P);
        const uint64_t len = gen() % (120*P);
        const uint64_t fail = gen() % 215 * P;
        std::vector<uint64_t> reference;
        if (addr && len) {
            for (auto cur = addr/P*P; cur < addr + len; cur += P) {
                const auto after = pieces.upper_bound(cur);
                if (cur == 0 || cur == fail || after == pieces.begin()) continue;
                const auto& r = std::prev(after)->second;
                if (cur+P <= r.guest_vaddr + r.size_bytes) reference.push_back(cur);
            }
        }
        ARMGT_CHECK(Probe(pieces, addr, len, fail).pages == reference);
    }
    return 0;
}
