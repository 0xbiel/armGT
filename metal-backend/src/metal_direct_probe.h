#pragma once

#include <armgt/metal_graphics_pm4.hpp>
#include <armgt/metal_guest_shader.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <map>
#include <span>
#include <string>
#include <tuple>

namespace armgt::metal {

// Opt-in, process-local diagnostic for missing Direct passes. The directory
// must already exist. Never record memory contents, guest addresses, or user
// data registers. Shader words stay in the explicitly selected local folder.
class DirectPassProbe {
    using Key = std::tuple<std::uint64_t, std::uint64_t, std::uint32_t, std::uint32_t, std::uint32_t>;
    std::mutex mutex;
    std::size_t bytes{};
    std::filesystem::path root;
    static constexpr std::size_t limit = 4u << 20;

    bool Write(const std::filesystem::path& path, std::span<const std::uint32_t> code,
               std::size_t& used, std::size_t max_bytes) {
        const auto size = code.size_bytes();
        if (!size || size > max_bytes - used) return false;
        auto* f = std::fopen(path.c_str(), "wbx");
        if (!f) return false;
        used += size;
        const auto written = std::fwrite(code.data(), 1, size, f);
        return std::fclose(f) == 0 && written == size;
    }

public:
    explicit DirectPassProbe(const char* path) : root(path ? path : "") {}

    struct Pair {
        std::uint64_t vs, ps;
        std::uint32_t primitive, input_ena, input_addr;
        bool verified{};
    };
    struct Row {
        std::size_t number{};
        std::string phase{"unknown"};
    };

    static DirectPassProbe& Current() {
        static DirectPassProbe probe(std::getenv("ARMGT_DIRECT_PASS_PROBE"));
        return probe;
    }

    // Only missing profiles lack verified module hashes. Read CPU-visible
    // words on the sparse diagnostic sample, never invoke a GPU reader.
    Row Lookup(const GuestMemoryMap& memory, Pair pair, bool prefer_early) {
        if (!pair.verified) {
            if (!pair.vs || !pair.ps) return {};
            auto vs = ReadMetalGuestShader(memory, pair.vs, kMaxMetalGraphicsShaderWords);
            auto ps = ReadMetalGuestShader(memory, pair.ps, kMaxMetalGraphicsShaderWords);
            if (!vs || !ps) return {};
            pair.vs = vs->hash;
            pair.ps = ps->hash;
        }
        const Key key{pair.vs, pair.ps, pair.primitive, pair.input_ena, pair.input_addr};
        std::unique_lock lock(mutex, std::try_to_lock);
        if (!lock) return {0, "busy"};
        if (prefer_early) {
            if (const auto it = early_rows.find(key); it != early_rows.end()) return it->second;
        }
        if (const auto it = rows.find(key); it != rows.end()) return it->second;
        if (const auto it = late_rows.find(key); it != late_rows.end()) return it->second;
        return {};
    }

    static unsigned MrtProfile(const MetalGuestDraw& draw) {
        const auto& s = draw.state;
        if (s.stage_enable || draw.count > 4) return 0;
        const auto target = s.color_target_mask;
        const auto shader = s.shaders.color_shader_mask;
        if (target == 0xff && shader == 0xff && s.color_export == 0x44) return 1;
        if (target == 0xffff && shader == 0x1337 && s.color_export == 0x4444) return 2;
        if ((target == 0xffff || target == 0xff) && shader == 0x71 && s.color_export == 0x44) return 3;
        return 0;
    }

private:
    // IDs 1..384 and the ordinary four MiB budget remain independent.
    std::map<Key, Row> rows, early_rows, late_rows;
    std::size_t early_bytes{}, late_bytes{};
    static constexpr std::size_t early_limit = 192u << 10;
    static constexpr std::size_t late_limit = 1024u << 10;
public:

    void Capture(const MetalGuestDraw& draw, const MetalGuestShader* vs, const MetalGuestShader* ps,
                 const char* phase, bool early = false, bool late_candidate = false,
                 std::span<const std::uint32_t> fetch = {}, bool distinct_vertex = false) {
        if (root.empty() || !vs || !ps) return;
        const auto& s = draw.state;
        const auto& a = s.shaders;
        const auto& v = s.Program(MetalGuestGraphicsStage::Vs);
        const auto& p = s.Program(MetalGuestGraphicsStage::Ps);
        std::lock_guard lock(mutex);
        const Key key{vs->hash, ps->hash, s.primitive, a.ps_input_ena, a.ps_input_addr};
        // A race may be loaded after all ordinary sample slots fill. Keep
        // IDs 401..416 for selected late failures and their producers.
        const bool late = !early && (rows.size() >= 384 || bytes >= limit);
        if (late && (!late_candidate || rows.contains(key))) return;
        if (late && distinct_vertex) {
            unsigned vertices = 0;
            for (const auto& [prior, row] : late_rows) {
                if (row.phase != "vs") continue;
                if (std::get<0>(prior) == vs->hash || ++vertices >= 6) return;
            }
        }
        auto& table = late ? late_rows : early ? early_rows : rows;
        auto& used = late ? late_bytes : early ? early_bytes : bytes;
        const auto cap = late ? late_limit : early ? early_limit : limit;
        if (table.size() >= (late ? 64u : early ? 16u : 384u) || used >= cap) return;
        if (late && (ps->code.size() + vs->code.size()) > (cap - used) / sizeof(std::uint32_t)) return;
        const auto [it, inserted] = table.try_emplace(key);
        if (!inserted) return;
        const auto number = (late ? 400u : early ? 384u : 0u) + table.size();
        const auto prefix = std::to_string(number);
        if (!Write(root / (prefix + ".ps"), ps->code, used, cap) ||
            !Write(root / (prefix + ".vs"), vs->code, used, cap)) return;
        if (!fetch.empty()) Write(root / (prefix + ".fetch"), fetch, used, cap);
        if (auto* out = std::fopen((root / "passes.tsv").c_str(), "a")) {
            std::fprintf(out, "%zu\t%s\t%zu\t%zu\t%llx\t%llx\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x"
                         "\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x\t%x",
                number, phase, ps->code.size(), vs->code.size(), static_cast<unsigned long long>(ps->hash),
                static_cast<unsigned long long>(vs->hash), s.primitive, draw.count, draw.initiator, unsigned(bool(draw.indices)),
                s.index_offset, s.instances, draw.first_instance, a.ps_input_ena, a.ps_input_addr, a.barycentric_control,
                a.num_interp, a.color_shader_mask, s.color_target_mask, s.color_export, a.depth_shader_control,
                a.z_export_format, v.Resources1(), v.Resources2(), p.Resources1(), p.Resources2(),
                a.vs_output_control, a.vertex_sgpr_offset, a.instance_sgpr_offset, s.color.info, s.color.attrib,
                s.color.view, a.blend_control[0], a.clipper_control, a.aa_config);
            for (const auto input : a.ps_inputs) std::fprintf(out, "\t%x", input);
            std::fputc('\n', out);
            if (std::fclose(out)) return;
            it->second = {number, phase};
            if (MrtProfile(draw)) {
                std::fprintf(stderr, "[armgt-direct-mrt] pass_id=%zu phase=%s early=%u vs_words=%zu ps_words=%zu "
                    "masks=%x/%x/%x control=%x\n", number, phase, unsigned(early), vs->code.size(),
                    ps->code.size(), s.color_target_mask, a.color_shader_mask, s.color_export, a.color_control);
                for (unsigned i = 0; i < 4; ++i) {
                    if (!((s.color_export >> (4 * i)) & 15u)) continue;
                    const auto& b = s.ColorTarget(i);
                    std::fprintf(stderr, "[armgt-direct-mrt-target] pass_id=%zu target=%u cb=%x/%x/%x "
                        "size=%ux%u pitch=%u blend=%x\n", number, i, b.info, b.attrib, b.view,
                        b.extent & 65535u, b.extent >> 16, ((b.pitch & 2047u) + 1u) * 8u, a.blend_control[i]);
                }
            }
        }
    }
};

} // namespace armgt::metal
