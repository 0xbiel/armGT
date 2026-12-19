#pragma once

#include "armgt/metal_graphics_pm4.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>

namespace armgt::metal {

// A pass can fail before the compiler ever sees the input bytecode. Use only
// render state already read by PM4 for grouping, never shader or image addresses.
// Keep each outcome separate so a high draw count cannot hide all the failures.
struct DirectPassStats {
    enum Outcome : unsigned { Missing, Blocked, Encoded, Count };
    using Target = std::array<std::uint32_t, 10>;
    struct Source {
        std::uint32_t shader_words, format, width, height, layers, levels, owners, kind, base, da;
        std::string_view reason;
        auto operator<=>(const Source&) const = default;
    };
    std::array<std::map<Target, std::uint64_t>, Count> targets;
    std::map<Source, std::uint64_t> sources;
    std::map<Target, std::uint64_t> scene_inputs;
    // The global ranking can hide a display draw behind many offscreen
    // passes. Keep up to eight distinct misses per display program length.
    struct ScreenSource {
        Source request;
        std::string_view stage;
        std::uint32_t slot, width, height;
        bool same_base, complete, written, generation, seeded;
        auto operator<=>(const ScreenSource&) const = default;
    };
    std::map<std::uint32_t, std::map<ScreenSource, std::uint64_t>> screen_sources;
    std::uint64_t screen_overflow{};
    std::uint64_t bgra_accepted{}, bgra_disabled{}, view_missing{}, view_alias{}, view_shape{};
    std::uint64_t bgr10_accepted{}, bgr10_disabled{};
    std::uint64_t readonly_depth_copies{}, readonly_depth_hits{};
    std::uint64_t ace_orders{}, ace_waits{};
    std::uint64_t mip_chains{}, mip_colors{}, mip_compute{}, mip_cpu{};
    std::array<std::uint64_t, 16> vertex_mips{};
    std::map<std::string_view, std::uint64_t> vertex_mip_misses;
    std::uint64_t mip_cpu_targets{};
    using MipArchive = std::array<unsigned, 14>;
    std::map<MipArchive, std::uint64_t> mip_archives;
    std::array<std::uint64_t, MetalGuestTextureMipList::kCapacity> mip_failed{};
    std::uint64_t overflow{};
    // Transient equality check against large composite inputs. A matching
    // base is a candidate only. Aliasing, offsets and compute writes make
    // it unsuitable as a producer proof. Never print the base itself.
    struct PriorTargets {
        std::array<std::uint64_t, Count> counts{};
        std::array<std::uint32_t, Count> last_ps{};
    };
    std::map<std::uint32_t, PriorTargets> prior_targets;
    struct MissingOwner {
        std::uint32_t shader_words, slot, width, height, format;
        bool gpu, complete;
        std::array<std::uint32_t, Count> prior_ps;
        auto operator<=>(const MissingOwner&) const = default;
    };
    std::map<MissingOwner, std::uint64_t> missing_owners;

    void RecordOwnerMiss(const Source& source, std::uint32_t slot, std::uint64_t address,
                         bool gpu, bool complete) {
        const auto it = prior_targets.find(static_cast<std::uint32_t>(address >> 8));
        const auto& prior = it == prior_targets.end() ? PriorTargets{} : it->second;
        Add(missing_owners, MissingOwner{source.shader_words, slot, source.width, source.height,
            source.format, gpu, complete, prior.last_ps}, 1);
    }

    static bool Enabled() {
        static const bool enabled = [] {
            const auto* option = std::getenv("ARMGT_DIRECT_PASS_STATS");
            return option && !std::strcmp(option, "1");
        }();
        return enabled;
    }

    template<class K>
    void Add(std::map<K, std::uint64_t>& table, const K& key, std::uint64_t count) {
        if (auto found = table.find(key); found != table.end()) found->second += count;
        else if (table.size() < 256) table.emplace(key, count);
        else overflow += count;
    }

    void RecordScreenSource(const ScreenSource& key) {
        const auto words = key.request.shader_words;
        if (!words) return;
        auto group = screen_sources.find(words);
        if (group == screen_sources.end()) {
            if (screen_sources.size() >= 32) { ++screen_overflow; return; }
            group = screen_sources.try_emplace(words).first;
        }
        auto& table = group->second;
        if (auto found = table.find(key); found != table.end()) ++found->second;
        else if (table.size() < 8) table.emplace(key, 1);
        else ++screen_overflow;
    }

    static Target Key(const MetalGraphicsState& s, unsigned site) {
        const auto& ps = s.Program(MetalGuestGraphicsStage::Ps);
        const auto& vs = s.Program(MetalGuestGraphicsStage::Vs);
        return {s.color.extent, s.color.info, s.color_target_mask, s.stage_enable, s.primitive,
                vs.Resources1(), ps.Resources1(), ps.Resources2(), s.shaders.ps_input_addr, site};
    }

    // Count input elements, not covered pixels, generated primitives or actual
    // VS invocations. Indirect batches have no reliable CPU-side element count.
    void RecordMissing(const MetalGuestDraw& draw) {
        const auto& s = draw.state;
        Record(Missing, s, 1);
        if (!draw.count || draw.indirect_args_address || !s.instances ||
            (s.color.extent & 65535u) < 1280 || (s.color.extent >> 16) < 720) return;
        Add(scene_inputs, Key(s, 0), std::uint64_t(draw.count) * s.instances);
    }

    void Record(Outcome outcome, const MetalGraphicsState& s, std::uint64_t count, unsigned site = 0) {
        if (!count) return;
        const auto& ps = s.Program(MetalGuestGraphicsStage::Ps);
        Add(targets[outcome], Key(s, site), count);
        auto mask = s.color_target_mask;
        for (std::size_t i = 0; mask && i < kMetalColorTargetCount; ++i, mask >>= 4) {
            if (!(mask & 15u)) continue;
            const auto& target = s.ColorTarget(i);
            if (!target.base || (target.extent & 65535u) < 640 || (target.extent >> 16) < 360) continue;
            if (prior_targets.size() == 128 && !prior_targets.contains(target.base)) continue;
            auto& history = prior_targets[target.base];
            history.counts[outcome] += count;
            history.last_ps[outcome] = ps.Resources1();
        }
    }

    void ReportCandidate(std::size_t words, std::uint64_t seq, unsigned slot, std::uint64_t address) const {
        const auto it = prior_targets.find(static_cast<std::uint32_t>(address >> 8));
        const auto h = it == prior_targets.end() ? PriorTargets{} : it->second;
        std::fprintf(stderr, "[armgt-direct-composite-candidate] ps_words=%zu seq=%llu slot=%u missing=%llu "
                     "blocked=%llu encoded=%llu last_ps=%x/%x/%x\n",
                     words, static_cast<unsigned long long>(seq), slot,
                     static_cast<unsigned long long>(h.counts[Missing]),
                     static_cast<unsigned long long>(h.counts[Blocked]),
                     static_cast<unsigned long long>(h.counts[Encoded]),
                     h.last_ps[Missing], h.last_ps[Blocked], h.last_ps[Encoded]);
    }

    template<class Top>
    void Report(Top top) const {
        static constexpr const char* outcomes[] = {"missing", "blocked", "encoded"};
        for (unsigned i = 0; i < Count; ++i) {
            top(targets[i], [i](const Target& k, auto n, unsigned rank) {
                std::fprintf(stderr, "[armgt-direct-target] result=%s rank=%u count=%llu size=%ux%u "
                    "cb=%x mask=%x stage=%x prim=%x vs=%x ps=%x/%x inputs=%x site=%u\n", outcomes[i], rank,
                    static_cast<unsigned long long>(n), k[0] & 65535u, k[0] >> 16, k[1], k[2],
                    k[3], k[4], k[5], k[6], k[7], k[8], k[9]);
            });
        }
        // Small reflection faces can dominate the aggregate ranking.
        auto scene = targets[Missing];
        std::erase_if(scene, [](const auto& entry) {
            return (entry.first[0] & 65535u) < 1280 || (entry.first[0] >> 16) < 720;
        });
        top(scene, [](const Target& k, auto n, unsigned rank) {
            std::fprintf(stderr, "[armgt-direct-scene-missing] rank=%u count=%llu size=%ux%u "
                "cb=%x mask=%x stage=%x prim=%x vs=%x ps=%x/%x inputs=%x\n", rank,
                static_cast<unsigned long long>(n), k[0] & 65535u, k[0] >> 16, k[1], k[2],
                k[3], k[4], k[5], k[6], k[7], k[8]);
        });
        top(scene_inputs, [](const Target& k, auto n, unsigned rank) {
            std::fprintf(stderr, "[armgt-direct-scene-inputs] rank=%u elements=%llu size=%ux%u "
                "cb=%x mask=%x stage=%x prim=%x vs=%x ps=%x/%x inputs=%x\n", rank,
                static_cast<unsigned long long>(n), k[0] & 65535u, k[0] >> 16, k[1], k[2],
                k[3], k[4], k[5], k[6], k[7], k[8]);
        });
        top(missing_owners, [](const MissingOwner& k, auto n, unsigned rank) {
            std::fprintf(stderr, "[armgt-direct-owner-miss] rank=%u count=%llu ps_words=%u slot=%u size=%ux%u "
                "format=%u gpu=%u complete=%u prior_missing=%x prior_blocked=%x prior_encoded=%x\n",
                rank, static_cast<unsigned long long>(n), k.shader_words, k.slot, k.width, k.height, k.format,
                unsigned(k.gpu), unsigned(k.complete), k.prior_ps[Missing], k.prior_ps[Blocked], k.prior_ps[Encoded]);
        });
        top(sources, [](const Source& s, auto n, unsigned rank) {
            std::fprintf(stderr, "[armgt-direct-source] rank=%u count=%llu ps_words=%u format=%u "
                "size=%ux%u layers=%u levels=%u owners=%x kind=%u base=%u da=%u reject=%.*s\n", rank,
                static_cast<unsigned long long>(n), s.shader_words, s.format, s.width, s.height,
                s.layers, s.levels, s.owners, s.kind, s.base, s.da, static_cast<int>(s.reason.size()), s.reason.data());
        });
        for (const auto& [words, table] : screen_sources) {
            top(table, [](const ScreenSource& k, auto n, unsigned rank) {
                if (rank > 2) return;
                const auto& s = k.request;
                std::fprintf(stderr, "[armgt-direct-screen-source] ps_words=%u rank=%u count=%llu slot=%u "
                    "stage=%.*s reject=%.*s format=%u kind=%u size=%ux%u layers=%u levels=%u base=%u da=%u "
                    "owners=%x color=%ux%u same=%u complete=%u written=%u generation=%u seeded=%u\n",
                    s.shader_words, rank, static_cast<unsigned long long>(n), k.slot,
                    static_cast<int>(k.stage.size()), k.stage.data(), static_cast<int>(s.reason.size()), s.reason.data(),
                    s.format, s.kind, s.width, s.height, s.layers, s.levels, s.base, s.da, s.owners, k.width, k.height,
                    unsigned(k.same_base), unsigned(k.complete), unsigned(k.written), unsigned(k.generation),
                    unsigned(k.seeded));
            });
        }
        if (screen_overflow)
            std::fprintf(stderr, "[armgt-direct-screen-source] overflow=%llu\n",
                         static_cast<unsigned long long>(screen_overflow));
        if (mip_cpu_targets)
            std::fprintf(stderr, "[armgt-direct-mips] cpu_targets=%llu\n", mip_cpu_targets);
        top(mip_archives, [](const MipArchive& k, auto n, unsigned rank) {
            std::fprintf(stderr, "[armgt-direct-mip-archive] rank=%u count=%llu level=%u size=%ux%u "
                "pitch=%u layout=%u source=%ux%u src_pitch=%u tile=%u encoding=%u dirty=%u tight=%u "
                "complete=%u target=%u\n", rank, static_cast<unsigned long long>(n), k[0], k[1], k[2],
                k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11], k[12], k[13]);
        });
        for (const auto& [reason, n] : vertex_mip_misses)
            std::fprintf(stderr, "[armgt-direct-vertex-mip] miss=%.*s count=%llu\n", int(reason.size()), reason.data(), n);
        for (unsigned l = 0; l < vertex_mips.size(); ++l)
            if (vertex_mips[l]) std::fprintf(stderr, "[armgt-direct-vertex-mip] ready=%u count=%llu\n", l, vertex_mips[l]);
        if (mip_chains)
            std::fprintf(stderr, "[armgt-direct-mips] chains=%llu colors=%llu compute=%llu cpu=%llu\n",
                         mip_chains, mip_colors, mip_compute, mip_cpu);
        for (unsigned i = 0; i < mip_failed.size(); ++i)
            if (mip_failed[i]) std::fprintf(stderr, "[armgt-direct-mips] level=%u failed=%llu\n", i, mip_failed[i]);
        if (ace_orders)
            std::fprintf(stderr, "[armgt-direct-ace] ordered=%llu waits=%llu\n", ace_orders, ace_waits);
        if (readonly_depth_copies || readonly_depth_hits)
            std::fprintf(stderr, "[armgt-direct-readonly-depth] copies=%llu hits=%llu\n",
                         readonly_depth_copies, readonly_depth_hits);
        if (bgra_accepted || bgra_disabled || bgr10_accepted || bgr10_disabled ||
            view_missing || view_alias || view_shape)
            std::fprintf(stderr, "[armgt-direct-color-view] bgra=%llu disabled=%llu missing=%llu "
                         "alias=%llu shape=%llu bgr10=%llu bgr10_disabled=%llu\n", bgra_accepted,
                         bgra_disabled, view_missing, view_alias, view_shape, bgr10_accepted, bgr10_disabled);
        if (overflow)
            std::fprintf(stderr, "[armgt-direct-target] overflow=%llu\n",
                         static_cast<unsigned long long>(overflow));
    }
};

} // namespace armgt::metal
