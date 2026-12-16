#include "metal_fragment_partners.h"
#include "test_check.hpp"

#include <atomic>
#include <thread>
#include <vector>

using namespace armgt;
using metal::FragmentLookup;
using metal::FragmentPartners;

namespace {

MetalVerifiedRasterPrograms Make(std::uint32_t id, bool dual) {
    MetalVerifiedRasterPrograms result;
    result.vertex.srt.emplace();
    result.vertex.has_only_raster_effects = true;
    auto& f = result.fragment.emplace();
    f.has_only_raster_effects = true;
    f.color_write_masks.fill(0u);
    f.color_write_masks[0] = 15;
    if (dual) f.color_write_masks[1] = 7;
    f.program.gcn = {47, id, 5};
    f.program.spirv = {123, id, dual ? 3u : 1u};
    f.program.resources1 = 7;
    f.program.resources2 = 5;
    auto& srt = f.srt.emplace();
    srt.dword_count = 172;
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{2, 3, 4};
    return result;
}

void VerifyHints() {
    FragmentPartners hints;
    auto single = Make(1, false);
    auto dual = Make(1, true);
    FragmentLookup missing{nullptr, single};
    ARMGT_CHECK(!missing && missing.Find().empty());
    const FragmentLookup request{&hints, single};
    ARMGT_CHECK(request && request.set == 2 && request.binding == 3 && request.dwords == 172);
    ARMGT_CHECK(request.Find().empty());
    hints.Observe(single);
    ARMGT_CHECK(request.Find().empty());
    auto rejected = [&](MetalVerifiedRasterPrograms p) {
        hints.Observe(p);
        ARMGT_CHECK(request.Find().empty());
    };
    auto bad = dual;
    bad.vertex.srt.reset();
    rejected(bad);
    bad = dual;
    bad.fragment.reset();
    rejected(bad);
    bad = dual;
    bad.fragment->color_write_masks[5].reset();
    rejected(bad);
    bad = dual;
    bad.fragment->color_write_masks[4] = 1;
    rejected(bad);
    bad = dual;
    bad.fragment->has_only_raster_effects = false;
    rejected(bad);
    bad = dual;
    bad.vertex.has_only_raster_effects = false;
    rejected(bad);
    bad = dual;
    bad.fragment->program.resources1++;
    rejected(bad);
    bad = dual;
    bad.fragment->program.resources2++;
    rejected(bad);
    bad = dual;
    bad.fragment->program.spirv = MetalShaderWords::Words(65537);
    rejected(bad);
    rejected(Make(2, true));
    ARMGT_CHECK(!FragmentLookup(&hints, dual));
    hints.Observe(dual);
    const auto snapshot = request.Find();
    ARMGT_CHECK(snapshot == dual.fragment->program.spirv);
    ARMGT_CHECK(!(snapshot == single.fragment->program.spirv));
    for (unsigned i = 0; i < FragmentPartners::kCapacity; ++i) hints.Observe(Make(3, true));
    ARMGT_CHECK(request.Find() == snapshot);
    for (unsigned i = 0; i < FragmentPartners::kCapacity; ++i) hints.Observe(Make(i + 4, true));
    ARMGT_CHECK(request.Find().empty());
    ARMGT_CHECK(snapshot.Get().at(1) == 1 && snapshot.Get().at(2) == 3);
}

void VerifyFragmentOnly() {
    FragmentPartners hints;
    const auto single = Make(3, false);
    const auto dual = Make(3, true);
    const FragmentLookup request{&hints, single};
    auto stage = *dual.fragment;
    stage.has_only_raster_effects = false;
    hints.ObserveFragment(stage);
    hints.ObserveFragment(*single.fragment);
    ARMGT_CHECK(request.Find().empty());
    stage = *dual.fragment;
    stage.color_write_masks[1].reset();
    hints.ObserveFragment(stage);
    ARMGT_CHECK(request.Find().empty());
    hints.ObserveFragment(*dual.fragment);
    ARMGT_CHECK(request.Find() == dual.fragment->program.spirv);
    ARMGT_CHECK(FragmentLookup(&hints, Make(4, false)).Find().empty());
}

void VerifyByteLimit() {
    FragmentPartners hints;
    const FragmentLookup request{&hints, Make(1, false)};
    for (unsigned i = 1; i <= 64; ++i) {
        auto p = Make(i, true);
        p.fragment->program.spirv = MetalShaderWords::Words(65536, i);
        hints.Observe(p);
        if (i == 63) ARMGT_CHECK(request.Find().size() == 65536);
    }
    ARMGT_CHECK(request.Find().empty());
}

void VerifySharing() {
    FragmentPartners hints;
    std::atomic<bool> bad{};
    std::vector<std::thread> jobs;
    for (unsigned i = 0; i < 6; ++i) {
        jobs.emplace_back([&, i] {
            for (unsigned j = 0; j < 512; ++j) {
                const auto id = (97 * j + i * 3) % 199;
                const auto dual = Make(id, true);
                hints.Observe(dual);
                const auto result = FragmentLookup(&hints, Make(id, false)).Find();
                if (!result.empty() && !(result == dual.fragment->program.spirv)) bad.store(true);
            }
        });
    }
    for (auto& t : jobs) t.join();
    ARMGT_CHECK(!bad.load());
}

} // namespace

int main() {
    VerifyHints();
    VerifyFragmentOnly();
    VerifyByteLimit();
    VerifySharing();
}
