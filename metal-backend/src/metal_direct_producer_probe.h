#pragma once

#include "metal_direct_pass_stats.h"
#include "metal_direct_probe.h"

#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_direct_images.hpp"

#include <algorithm>
#include <array>
#include <optional>

namespace armgt::metal {

// Keep a short selection/encoding history only until the next display
// composite. Selection can run ahead of encoding. This is diagnostic evidence,
// never an ownership proof or a dependency used by rendering.
struct DirectProducerProbe {
    using Outcome = DirectPassStats::Outcome;
    using Source = DirectPassStats::Source;
    struct Failure {
        Source request{};
        // Transient equality keys only. Never log guest addresses. A mip
        // may have a different render target from its chain's level zero.
        std::uint64_t level_address{}, image_address{};
        unsigned slot{UINT32_MAX};
    };
    struct Event {
        MetalGuestColorTarget target;
        DirectPassProbe::Pair pair;
        std::uint32_t slot, count, vs, vs2, ps, ps2, mask, shader_mask, exports, site;
        Outcome outcome;
        Failure rejected;
    };
    std::array<Event, 64> recent{};
    std::size_t written{};

    static bool Enabled() {
        static const bool enabled = [] {
            const auto* signal = std::getenv("ARMGT_DIRECT_SIGNAL");
            const auto* folder = std::getenv("ARMGT_DIRECT_PASS_PROBE");
            return signal && !std::strcmp(signal, "1") && folder && *folder;
        }();
        return enabled;
    }

    void Record(Outcome outcome, const MetalGuestDraw& draw, unsigned site = 0,
                const MetalVerifiedRasterPrograms* verified = nullptr, const Failure* source = nullptr) {
        if (!Enabled()) return;
        const auto& s = draw.state;
        const auto& ps = s.Program(MetalGuestGraphicsStage::Ps);
        const auto& vs = s.Program(MetalGuestGraphicsStage::Vs);
        if (s.stage_enable || (draw.count > 4 && ps.Resources1() != 0x2c0146 &&
            ps.Resources1() != 0x2c0105 && ps.Resources1() != 0x2c0186)) return;
        auto mask = s.color_target_mask;
        for (unsigned i = 0; mask && i < kMetalColorTargetCount; ++i, mask >>= 4) {
            const auto& target = s.ColorTarget(i);
            if (!(mask & 15u) || !target.base || (target.extent & 65535u) < 120 || (target.extent >> 16) < 64 ||
                !((s.color_export >> (4 * i)) & 15u) ||
                !((s.shaders.color_shader_mask >> (4 * i)) & mask & 15u)) continue;
            const auto& a = s.shaders;
            DirectPassProbe::Pair pair{vs.Address(), ps.Address(), s.primitive, a.ps_input_ena, a.ps_input_addr};
            if (verified && verified->fragment && verified->vertex.program.orb_hash &&
                verified->fragment->program.orb_hash) {
                pair.vs = *verified->vertex.program.orb_hash;
                pair.ps = *verified->fragment->program.orb_hash;
                pair.verified = true;
            }
            const MetalGuestColorTarget shape{target.base, target.pitch, target.slice, target.view,
                                              target.info, target.attrib, target.extent};
            recent[written++ % recent.size()] = {shape, pair, i, draw.count, vs.Resources1(), vs.Resources2(),
                ps.Resources1(), ps.Resources2(), s.color_target_mask, a.color_shader_mask, s.color_export, site, outcome,
                source ? *source : Failure{}};
        }
    }

    const Event& AtAge(std::size_t age) const {
        return recent[(written - age - 1) % recent.size()];
    }

    // Only walk toward earlier draws. Prefer an exact level match to a
    // different mip of the same chain, even if the latter was more recent.
    std::optional<std::size_t> Previous(std::size_t age) const {
        const auto limit = std::min(written, recent.size());
        if (age >= limit) return {};
        const auto& input = AtAge(age).rejected;
        std::optional<std::size_t> chain;
        for (auto i = age + 1; i < limit; ++i) {
            const auto base = std::uint64_t{AtAge(i).target.base} << 8;
            if (!base) continue;
            if (input.level_address == base) return i;
            if (!chain && input.image_address == base) chain = i;
        }
        return chain;
    }

    void Report(const GuestMemoryMap& memory, std::size_t words, std::uint64_t seq, unsigned slot,
                const MetalDirectImageRequirement& req) const {
        if (!Enabled() || !written || (slot != 0 && slot != 4) ||
            req.native.width != 1920 || req.native.height != 1080) return;
        const auto* image = DecodeMetalGuestTextureCached(req.words, req.native.format, req.backing);
        if (!image || image->address != req.address) return;
        static constexpr const char* outcomes[] = {"missing", "blocked", "encoded"};
        unsigned reported = 0;
        for (std::size_t age = 0; age < std::min(written, recent.size()) && reported < 6; ++age) {
            const auto& e = AtAge(age);
            if (e.target.extent != (1920u | (1080u << 16)) ||
                (std::uint64_t{e.target.base} << 8) != req.address) continue;
            const auto surface = ResolveMetalColorTarget(e.target);
            const auto* layout = !surface ? "unknown" :
                AliasesMetalColorBacking(*surface, *image) ? "exact" :
                AliasesMetalColorSubregion(*surface, *image) ? "region" : "different";
            const auto row = DirectPassProbe::Current().Lookup(memory, e.pair,
                e.outcome == DirectPassStats::Missing);
            const auto& r = e.rejected.request;
            const auto reason = r.reason.empty() ? std::string_view{"-"} : r.reason;
            std::fprintf(stderr, "[armgt-direct-composite-producer] ps_words=%zu seq=%llu slot=%u age=%zu "
                "result=%s pass_id=%zu phase=%s pair=%s target=%u layout=%s cb=%x prim=%x count=%u "
                "vs=%x/%x ps=%x/%x masks=%x/%x/%x site=%u input=%u format=%u size=%ux%u owners=%x reject=%.*s\n",
                words, static_cast<unsigned long long>(seq), slot, age, outcomes[e.outcome],
                row.number, row.phase.c_str(), e.pair.verified ? "verified" : "snapshot", e.slot, layout,
                e.target.info, e.pair.primitive, e.count, e.vs, e.vs2, e.ps, e.ps2, e.mask, e.shader_mask, e.exports,
                e.site, r.shader_words, r.format, r.width, r.height, r.owners, int(reason.size()), reason.data());
            auto parent = age;
            for (unsigned hop = 1; hop <= 5 && AtAge(parent).rejected.level_address; ++hop) {
                const auto& input = AtAge(parent).rejected;
                const auto prior = Previous(parent);
                if (!prior) break;
                const auto& p = AtAge(*prior);
                const auto match = DirectPassProbe::Current().Lookup(memory, p.pair,
                    p.outcome == DirectPassStats::Missing);
                const auto& failed = p.rejected.request;
                const auto why = failed.reason.empty() ? std::string_view{"-"} : failed.reason;
                std::fprintf(stderr, "[armgt-direct-upstream] ps_words=%zu seq=%llu root=%zu hop=%u "
                    "from=%u slot=%u match=%s pass_id=%zu target=%u extent=%ux%u result=%s "
                    "input=%u format=%u size=%ux%u owners=%x reject=%.*s site=%u\n",
                    words, static_cast<unsigned long long>(seq), row.number, hop,
                    input.request.shader_words, input.slot,
                    input.level_address == (std::uint64_t{p.target.base} << 8) ? "level" : "chain",
                    match.number, p.slot, p.target.extent & 65535u, p.target.extent >> 16,
                    outcomes[p.outcome], failed.shader_words, failed.format, failed.width,
                    failed.height, failed.owners, int(why.size()), why.data(), p.site);
                parent = *prior;
            }
            ++reported;
        }
    }
};

} // namespace armgt::metal
