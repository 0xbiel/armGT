#pragma once

#include "metal_direct_link.h"
#include <armgt/metal_graphics_pm4.hpp>
#include <armgt/metal_guest_shader.hpp>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <map>

namespace armgt::metal {

// Local diagnostic for Direct-only geometry misses. Sample the first few
// draws and then sparsely, up to 64 attempts. Four complete profiles cost
// at most 1 MiB of shader code. Never persist addresses or user registers.
template<bool Patch>
class DirectStageProbe {
    using Stage = MetalGuestGraphicsStage;
    static constexpr std::array stages{Patch ? Stage::Ls : Stage::Es, Patch ? Stage::Hs : Stage::Gs, Stage::Vs, Stage::Ps};
    static constexpr std::array suffix{Patch ? ".ls" : ".es", Patch ? ".hs" : ".gs", ".vs", ".ps"};
    std::filesystem::path root;
    std::atomic<std::uint64_t> attempts{};
    std::mutex mutex;
    struct Profile { std::size_t id; bool pending{}, pending_layout{}; };
    std::map<std::array<std::uint64_t, 4>, Profile> seen;

public:
    explicit DirectStageProbe(const char* folder) : root(folder ? folder : "") {}

    template<class Read>
    void Capture(const MetalGuestDraw& draw, const Read& read, const MetalShaderInputMemory* inputs = nullptr) {
        const auto& s = draw.state;
        if (root.empty()) return;
        if constexpr (Patch) {
            if (s.primitive != 9 || s.stage_enable != 0x45 || s.color_target_mask != 0xff) return;
            if (const auto* filter129=std::getenv("ARMGT_BLUE_PATCH_PROBE"); filter129 && *filter129=='1') {
                if (s.ls_hs_config!=0x1160a && s.ls_hs_config!=0x1120d && s.ls_hs_config!=0x11809) return;
                if (s.shaders.ps_input_addr!=0xb01 || s.color.info!=0x42718) return;
                const auto v129 = s.Program(MetalGuestGraphicsStage::Vs).Resources1();
                const auto p129 = s.Program(MetalGuestGraphicsStage::Ps).Resources1();
                if ((v129!=0x32c0317 && v129!=0x32c0313) || (p129!=0x2c0314 && p129!=0x2c030f)) return;
            }
        } else if (s.primitive != 2 || s.stage_enable != 0xb0) return;
        const auto ticket = attempts.fetch_add(1, std::memory_order_relaxed);
        if (ticket >= 32 && (ticket % 4096 || ticket > 32 * 4096)) return;
        std::unique_lock lock(mutex, std::try_to_lock);
        if (!lock) return;
        if (seen.size() >= 4) {
            bool pending = false;
            if constexpr (Patch) for (const auto& entry : seen) pending |= entry.second.pending || entry.second.pending_layout;
            if (!pending) return;
        }
        std::array<MetalGuestShader, 4> shaders{};
        std::array<std::uint64_t, 4> key{};
        for (unsigned i = 0; i < stages.size(); ++i) {
            const auto address = s.Program(stages[i]).Address();
            if (!address) return;
            auto shader = read(address);
            if (!shader || shader->code.empty() || shader->code.size() > kMaxMetalGraphicsShaderWords) return;
            key[i] = shader->hash;
            shaders[i] = std::move(*shader);
        }
        const auto found = seen.find(key);
        if (found == seen.end() && seen.size() >= 4) return;
        const auto id = found == seen.end() ? seen.size() + 1 : found->second.id;
        const auto prefix = (Patch ? "p" : "g") + std::to_string(id);
        const auto save_fetch = [&](bool retry) {
            if (!inputs) return false;
            std::vector<std::uint32_t> controls;
            const auto fetch = DirectLocalFetchCode(*inputs, s, shaders[0].code, &controls);
            if (fetch.empty()) return false;
            const auto path = root / (prefix + (retry ? ".retry.fetch" : ".fetch"));
            auto* file = std::fopen(path.c_str(), "wbx");
            if (!file) return false;
            const auto written = std::fwrite(fetch.data(), sizeof(fetch[0]), fetch.size(), file);
            if (!std::fclose(file) && written == fetch.size()) {
                if (!controls.empty()) {
                    const auto name = path.string() + ".controls";
                    if (auto* out = std::fopen(name.c_str(), "wbx")) {
                        const auto n = std::fwrite(controls.data(), sizeof(controls[0]), controls.size(), out);
                        if (std::fclose(out) || n != controls.size()) std::remove(name.c_str());
                    }
                }
                return true;
            }
            std::remove(path.c_str());
            return false;
        };
        const auto save_layout = [&](bool retry) {
            if (!inputs) return false;
            const auto v = InspectDirectPatchLayout(*inputs, s, shaders[1].code, shaders[2].code);
            if (!v) return false;
            const auto path = root / (prefix + (retry ? ".retry.layout" : ".layout"));
            auto* file = std::fopen(path.c_str(), "wx");
            if (!file) return false;
            const auto written = std::fprintf(file, "ls=%u ds=%u patch_count=%u ds_base=%u patch=%u\n",
                v->local_stride, v->domain_stride, v->patch_count, v->domain_base, v->patch_stride);
            if (!std::fclose(file) && written > 0) return true;
            std::remove(path.c_str());
            return false;
        };
        if (found != seen.end()) {
            // A GPU-owned fetch may become CPU-readable on a later sample.
            // Never replace a successful capture or spend another stage slot.
            if constexpr (Patch) {
                if (found->second.pending && save_fetch(true)) found->second.pending = false;
                if (found->second.pending_layout && save_layout(true)) found->second.pending_layout = false;
            }
            return;
        }
        auto& profile = seen.emplace(key, Profile{id}).first->second;
        for (unsigned i = 0; i < stages.size(); ++i) {
            const auto& code = shaders[i].code;
            auto* file = std::fopen((root / (prefix + suffix[i])).c_str(), "wbx");
            if (!file) return;
            const auto written = std::fwrite(code.data(), sizeof(code[0]), code.size(), file);
            if (std::fclose(file) || written != code.size()) return;
        }
        if constexpr (Patch) {
            profile.pending = !save_fetch(false);
            profile.pending_layout = !save_layout(false);
            // Fixed-function state missing from patch.tsv. Keep this tied to
            // the original draw, never the retry, and omit all base addresses.
            const auto path = root / (prefix + ".targets");
            if (auto* file = std::fopen(path.c_str(), "wx")) {
                const auto& c = s.shaders;
                const auto written = std::fprintf(file,
                    "control=%x info0=%x info1=%x shader0=%x shader1=%x blend0=%x blend1=%x\n",
                    c.color_control, s.color.info, s.ColorTarget(1).info, c.color_info[0],
                    c.color_info[1], c.blend_control[0], c.blend_control[1]);
                if (std::fclose(file) || written <= 0) std::remove(path.c_str());
            }
        }
        if (auto* file = std::fopen((root / (Patch ? "patch.tsv" : "geometry.tsv")).c_str(), "a")) {
            std::fprintf(file, "%zu", id);
            for (unsigned i = 0; i < stages.size(); ++i) {
                const auto& p = s.Program(stages[i]);
                std::fprintf(file, "\t%zu\t%x\t%x", shaders[i].code.size(), p.Resources1(), p.Resources2());
            }
            const auto& g = s.geometry;
            const auto& a = s.shaders;
            for (auto word : {draw.count, draw.initiator, unsigned(bool(draw.indices)), s.instances,
                              s.primitive_restart, g.mode, g.output_primitive, g.input_stride,
                              g.output_stride, g.max_output_vertices, g.instance_count, g.streamout_config,
                              a.ps_input_ena, a.ps_input_addr, a.barycentric_control, a.num_interp,
                              a.color_shader_mask, s.color_target_mask, s.color_export, a.depth_shader_control,
                              a.z_export_format, a.vs_output_control, s.color.info, a.blend_control[0],
                              a.clipper_control, a.aa_config})
                std::fprintf(file, "\t%x", word);
            for (const auto input : a.ps_inputs) std::fprintf(file, "\t%x", input);
            if constexpr (Patch)
                std::fprintf(file, "\t%x\t%x\t%x\t%x", s.primitive, s.stage_enable, s.ls_hs_config, s.tess_config);
            std::fputc('\n', file);
            std::fclose(file);
        }
    }
};

using DirectGeometryProbe = DirectStageProbe<false>;
using DirectPatchProbe = DirectStageProbe<true>;

inline void ProbeDirectPatch(const MetalGuestDraw& draw, const GuestMemoryMap& map) {
    static DirectPatchProbe probe(std::getenv("ARMGT_DIRECT_PASS_PROBE"));
    // As with the stage snapshots, never synchronize or download guest
    // memory for diagnostics. A missing CPU snapshot leaves no fetch file.
    const MetalShaderInputMemory snapshot{map};
    probe.Capture(draw, [&](std::uint64_t address) {
        return ReadMetalGuestShader(map, address, kMaxMetalGraphicsShaderWords);
    }, &snapshot);
}

inline void ProbeDirectGeometry(const MetalGuestDraw& draw, const GuestMemoryMap& map) {
    static DirectGeometryProbe probe(std::getenv("ARMGT_DIRECT_PASS_PROBE"));
    probe.Capture(draw, [&](std::uint64_t address) {
        // GuestMemoryMap overload rejects GPU-written pages without materializing them.
        return ReadMetalGuestShader(map, address, kMaxMetalGraphicsShaderWords);
    });
}

} // namespace armgt::metal
