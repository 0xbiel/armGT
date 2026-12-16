#pragma once

#include "metal_warm_record.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace armgt::metal {

// Accept a small subset of generated SPIRV-Cross output. Keep each helper
// and entry byte-for-byte, with one namespace per translation unit.
struct FragmentBatch {
    using Text = std::string_view;
    static constexpr std::size_t SingleMin = 48u << 10;
    static constexpr std::size_t SingleMax = 192u << 10;
    static constexpr std::size_t TotalMax = 512u << 10;
    struct Unit {
        Text prefix;
        Text declarations;
        Text entry;
        std::string digest;

        std::string HostName() const { return "armgt_fragment_" + digest; }
    };

    static bool Name(char c) {
        return c == '_' || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    }
    static bool ContainsWord(Text text, Text word) {
        for (auto off = text.find(word); off != Text::npos; off = text.find(word, off + word.size())) {
            const auto next = off + word.size();
            if ((!off || !Name(text[off - 1])) && (next == text.size() || !Name(text[next]))) return true;
        }
        return false;
    }
    static bool Prefix(Text text) {
        bool saw_metal = false;
        while (!text.empty()) {
            const auto end = text.find('\n');
            if (end == Text::npos) return false;
            const auto line = text.substr(0, end);
            text.remove_prefix(end + 1);
            if (line == "#include <metal_stdlib>") {
                saw_metal = true;
                continue;
            }
            if (line.empty() || line == "#include <simd/simd.h>" || line == "#include <metal_simdgroup>" ||
                line == "#pragma clang diagnostic ignored \"-Wmissing-prototypes\"" ||
                line == "#pragma clang diagnostic ignored \"-Wunused-variable\"" ||
                line == "#pragma clang diagnostic ignored \"-Wmissing-braces\"" ||
                line == "#pragma clang diagnostic ignored \"-Wuninitialized\"") continue;
            return false;
        }
        return saw_metal;
    }

    static std::optional<Unit> Parse(const MetalMslSource& src) {
        const Text raw{src.source}, name{src.entry_point};
        if (raw.size() < SingleMin || raw.size() > SingleMax || name.empty() || name.size() > 128 ||
            !std::all_of(name.begin(), name.end(), Name) || (name.front() >= '0' && name.front() <= '9')) return {};
        constexpr Text use = "using namespace metal;";
        const auto top = raw.find(use);
        if (top == Text::npos || top > 2048 || !Prefix(raw.substr(0, top))) return {};
        const auto body = raw.substr(top + use.size());
        const auto frag = body.find("\nfragment ");
        if (frag == Text::npos || ContainsWord(body.substr(0, frag), "fragment") ||
            ContainsWord(body.substr(frag + 9), "fragment")) return {};
        for (unsigned char c : body) {
            if ((c < 32 && c != '\n' && c != '\t' && c != '\r') || c >= 127 ||
                c == '#' || c == '\\' || c == '"' || c == '\'') return {};
        }
        constexpr Text markers[] = {
            "__", "//", "/*", "*/", "host_name", "function_constant", "armgt_batch_", "armgt_fragment_",
            "armgt_pixel_samplers", "armgtDst", "stitchable", "visible_function_table", "intersection_function_table"
        };
        for (Text marker : markers) if (body.find(marker) != Text::npos) return {};
        constexpr Text keywords[] = {"namespace", "using", "vertex", "kernel", "extern", "asm", "threadgroup",
                                     "object", "mesh", "visible"};
        for (Text word : keywords) if (ContainsWord(body, word)) return {};
        const auto entry = body.substr(frag + 1);
        const auto brace = entry.find('{');
        if (brace == Text::npos) return {};
        const auto signature = entry.substr(0, brace);
        const auto p = signature.find('(');
        if (p == Text::npos || p <= name.size() || signature.substr(p - name.size(), name.size()) != name ||
            Name(signature[p - name.size() - 1])) return {};
        const auto end = body.find_last_not_of(" \n\t\r");
        if (end == Text::npos || body[end] != '}') return {};
        int braces = 0;
        for (std::size_t i = 0; i <= end; ++i) {
            if (i == frag + 1 && braces != 0) return {};
            if (body[i] == '{') ++braces;
            if (body[i] == '}' && --braces < 0) return {};
            if (i > frag + 1 + brace && i != end && braces == 0) return {};
        }
        if (braces) return {};
        // This digest is generated locally over the complete, single-entry
        // source. Neither user-supplied names nor cache filenames enter MSL.
        auto digest = msl::LibraryDigest(src);
        if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != Text::npos) return {};
        return Unit{raw.substr(0, top), raw.substr(top, use.size() + frag + 1), entry, std::move(digest)};
    }

    static std::string Assemble(std::span<const Unit> units) {
        if (units.size() < 2 || units.size() > 4) return {};
        std::string raw{units.front().prefix};
        for (const auto& unit : units) {
            if (unit.prefix != units.front().prefix || unit.digest.size() != 64 ||
                unit.digest.find_first_not_of("0123456789abcdef") != Text::npos) return {};
            if (std::count_if(units.begin(), units.end(), [&](const Unit& other) {
                    return other.digest == unit.digest;
                }) != 1) return {};
            raw += "\nnamespace armgt_batch_" + unit.digest + " {\n";
            raw += unit.declarations;
            raw += "[[host_name(\"" + unit.HostName() + "\")]] ";
            raw += unit.entry;
            raw += "\n}\n";
            if (raw.size() > TotalMax) return {};
        }
        return raw;
    }
};

} // namespace armgt::metal
