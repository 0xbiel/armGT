#include <armgt/direct/quad.hpp>
#include <armgt/direct/air_quad.hpp>
#include <array>
#include <cassert>
#include <iostream>

using namespace armgt::direct;

namespace {
using U = std::uint32_t;
constexpr QuadGroups::Group full{0, 64, 64}, tail{128, 1, 64};
constexpr U end = 0xbf810000u;
constexpr U row(U reg) {
    return 0x160000ffu | (8u << 17) | (reg << 9);
}
constexpr U pair(U a, U b) {
    return 0xd8dc0000u | a | (b << 8);
}
constexpr U read(U vg) {
    return 8u | (vg << 24);
}
constexpr U mirror(U a, U b) {
    return 0xd8380000u | (a << 2) | (b << 10);
}
constexpr U write(U a, U b) {
    return 6u | (a << 8) | (b << 16);
}

std::optional<QuadAccess> Plan(std::span<const U> code, QuadStage stage, QuadGroups::Group group = full) {
    std::string error;
    auto p = PlanQuadAccess(code, stage, group, error);
    assert(bool(p) == error.empty());
    return p;
}

air::VertexModule Compile(std::span<const U> words, QuadStage stage, U points=4) {
    auto groups = QuadGroups::Plan({36,36,64,0,144}, 0x4440, points, 36, 15360);
    assert(groups);
    air::VertexState state{};
    state.vgprs = 32;
    state.sgprs = 64;
    state.user_sgprs = stage == QuadStage::Domain ? 8 : 10;
    auto module = air::BuildQuadStage(words, state, stage, *groups);
    if (!module) assert(!module.entry.fetch && module.entry.name.empty() &&
                        module.entry.bindings.empty() && module.ir.empty());
    return module;
}

void mesh_domains() {
    // The actual domain uses a different input stride than the existing
    // compact surface. Verify both endpoints even on a short final group.
    struct Case { U word; PatchLayout layout; };
    constexpr Case cases[] = {
        {0x1120d, {24,176,13,5616,704}},
        {0x1160a, {32,208,10,7040,832}},
        {0x11809, {32,208,9,6912,832}}
    };
    for (const auto& [word, layout] : cases) {
        auto profile = IndexedMesh::Find(word);
        assert(profile && profile->Matches(layout));
        auto bad = layout;
        bad.domain_base += 4;
        assert(!profile->Matches(bad));
        const U last = layout.patch_stride / 4 - 1;
        std::array code{0xbeeb03ffu,0u,0x06080300u,0xc2040506u,0xc2048503u,0xc2030501u,
                        row(2),layout.patch_stride,0x4a1010ffu,layout.domain_base,
                        pair(0,last),read(10),0xf80008cfu,0x0b0a0100u,end};
        auto plan = [&](U capacity) {
            std::string error;
            return PlanQuadAccess(code,QuadStage::IndexedDomain,{capacity,1,capacity},error,word);
        };
        auto p = plan(layout.patch_count);
        assert(p && p->words.size() == 2 && p->words.front().byte_offset == 0 &&
               p->words.back().byte_offset == layout.patch_stride - 4);
        assert(!plan(layout.patch_count - 1));
        air::VertexState state{};
        state.vgprs = 40; state.sgprs = 104; state.user_sgprs = 8;
        auto m = air::BuildIndexedDomain(code,state,word);
        assert(m && m.entry.quad_domain);
        assert(!air::BuildIndexedDomain(code,state,word+1));
        assert(!air::BuildIndexedDomain(code,state));
        state.user_sgprs = 10;
        assert(!air::BuildIndexedDomain(code,state,word));
        for (auto idx : {3,4,5,7,9}) {
            code[idx] += 4;
            assert(!plan(layout.patch_count));
            code[idx] -= 4;
        }
        code[10] = pair(0,last+1);
        assert(!plan(layout.patch_count));
        code[10] = pair(0,last);
        code[3] = 0xc2020506; // overwrite s4 before the second descriptor use
        assert(!plan(layout.patch_count));
    }
}

void indexed_domain() {
    // Independent address microprogram: fetch two ends of the control block
    // and one companion dword, then export a position. No adjacent patch
    // or neighboring factor read is permitted.
    constexpr QuadGroups::Group batch{0,14,14};
    constexpr U add = 0x4a1010ffu; // v8 += literal
    std::array ds{0xbeeb03ffu,0u,0x084602f2u,0xbe8c0406u,0xbe8e0408u,0xc2a40d03u,
                  0xbe8a0408u,0xbe880406u,0xc2030901u,
                  row(2),640u,add,4032u,pair(0,159),read(10),
                  row(2),112u,add,12992u,0xd8d80060u,read(12),
                  0xf80008cfu,0x0b0a0100u,end};
    auto valid = [&]{ return Plan(ds,QuadStage::IndexedDomain,batch); };
    assert(valid() && !Plan(ds,QuadStage::IndexedDomain));
    air::VertexState state{};
    state.vgprs = 48;
    state.sgprs = 104;
    state.user_sgprs = 10;
    auto module = air::BuildIndexedDomain(ds,state);
    assert(module && module.entry.quad_domain);
    state.user_sgprs = 8;
    assert(!air::BuildIndexedDomain(ds,state));
    for (auto k : {3,5,8,10,12,16,18,19}) {
        ds[k] += 4;
        assert(!valid());
        ds[k] -= 4;
    }
    ds[13] = pair(0,160);
    assert(!valid());
}

void domain() {
    constexpr std::array ds{row(2),144u,pair(0,35),read(10),0xf80008cfu,0x0b0a0100u,end};
    const auto vs=Compile(ds,QuadStage::Domain);
    assert(vs && vs.entry.quad_domain && vs.entry.name == air::kVertexEntry);
    assert(Compile(ds,QuadStage::Domain,260).ir == vs.ir);
    assert(!Compile(ds,QuadStage::Hull));
    auto invalid=ds;
    invalid[2]=pair(0,36);
    assert(!Compile(invalid,QuadStage::Domain));
    // Read both the first and the final words of the 4 x 36 byte record.
    constexpr std::array code{row(2), 144u, pair(0, 35), read(10), end};
    const auto plan = Plan(code, QuadStage::Domain, tail);
    const std::vector<QuadTransfer> words{{QuadOp::RowLoad, 1, 0, 10}, {QuadOp::RowLoad, 1, 140, 11}};
    assert(plan && plan->words == words);
    for (const auto [at, value] : std::array<std::array<U, 2>, 6>{{{0, row(1)},
                                                                   {1, 140u},
                                                                   {1, 0x01000090u},
                                                                   {2, pair(0, 36)},
                                                                   {2, 0xd8d80001u},
                                                                   {3, read(255)}}}) {
        auto wrong = code;
        wrong[at] = value;
        assert(!Plan(wrong, QuadStage::Domain));
    }
    assert(!Plan(code, QuadStage::Hull));
    assert(!Plan(code, QuadStage::Domain, {0, 0, 64}));
    assert(!Plan(code, QuadStage::Domain, {0, 17, 16}));
    assert(!Plan(code, QuadStage::Domain, {0, 1, 65}));

    // A row computed in partial lanes cannot escape an EXEC restore.
    constexpr std::array partial{0xbe8c246au, row(2), 144u, 0xbefe040cu, pair(0, 1), read(10), end};
    assert(!Plan(partial, QuadStage::Domain));
    constexpr std::array conflict{row(2), 144u, 0xbf840002u, row(2), 72u, pair(0, 1), read(10), end};
    assert(!Plan(conflict, QuadStage::Domain));
    auto same = conflict;
    same[4] = 144;
    assert(Plan(same, QuadStage::Domain));
}

void hull() {
    // Build six distinct values from a row, store all six packed, then
    // mirror them in the LDS order inner[0..1], outer[0..3].
    constexpr std::array code{
        row(1),        144u,         pair(0, 1),    read(10),     pair(2, 3),    read(12),    pair(4, 5),
        read(14),
        0x160e0298u,          // v7 = 24 * patch
        0x160c02ffu,   96u,   // v6 = 96 * patch
        0x4a0c0cffu,   9216u, // v6 += 64 * 144, even on a short group
        0xc0800924u,   0xbf8c007fu,  0xe0785000u,   0x0a000a07u,  0xe0745010u,   0x0a000e07u, mirror(0, 1),
        write(14, 15), mirror(2, 3), write(10, 11), mirror(4, 5), write(12, 13), end};
    const auto kernel=Compile(code,QuadStage::Hull);
    if(!kernel) std::cerr << kernel.entry.error_pc << ": " << kernel.entry.reason << '\n';
    assert(kernel && !kernel.entry.quad_domain && kernel.entry.name == air::kQuadHullEntry);
    assert(Compile(code,QuadStage::Hull,260).ir == kernel.ir);
    assert(!Compile(code,QuadStage::Domain));
    const auto p = Plan(code, QuadStage::Hull);
    const auto t = Plan(code, QuadStage::Hull, tail);
    assert(p && t && t->words == p->words && p->words.size() == 18);
    for (U i = 0; i < 6; ++i) {
        const auto w = p->words[6 + i], m = p->words[12 + i];
        assert(w.op == QuadOp::FactorWrite && w.byte_offset == i * 4 && w.vgpr == 10 + i);
        assert(m.op == QuadOp::FactorMirror && m.byte_offset == i * 16 && m.vgpr == 10 + (i + 4) % 6);
    }
    assert(!Plan(code, QuadStage::Domain));
    assert(!Plan(code, QuadStage::Hull, {0, 1, 32}));
    for (const auto [at, value] : std::array<std::array<U, 2>, 12>{{{8, 0x160e029cu},
                                                                    {10, 80u},
                                                                    {12, 144u},
                                                                    {13, 0xc0800928u},
                                                                    {14, 0xbe8a0380u},
                                                                    {15, 0xe0785004u},
                                                                    {16, 0x0a000a06u},
                                                                    {17, 0xe0745014u},
                                                                    {18, 0x0a000b07u},
                                                                    {19, mirror(0, 2)},
                                                                    {20, write(15, 14)},
                                                                    {23, mirror(4, 6)}}}) {
        auto wrong = code;
        wrong[at] = value;
        assert(!Plan(wrong, QuadStage::Hull));
    }
    for (U word : {0x7e140280u, 0xbe8c246au, 0xbf840002u}) {
        std::vector<U> bad(code.begin(), code.end());
        bad.insert(bad.begin() + 17, word);
        assert(!Plan(bad, QuadStage::Hull));
    }
}
} // namespace
int main() {
    domain();
    indexed_domain();
    mesh_domains();
    hull();
    std::cout << "[PASS] Direct quad addresses and factor ordering\n";
}
