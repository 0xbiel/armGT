#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace armgt::metal::pixels {

// The normalized sampler is the fallback. Opt into the native pixel sampler
// only for S# descriptors whose XY filtering cannot use mips or derivatives.
inline constexpr bool Eligible(std::span<const std::uint32_t, 4> words) {
    constexpr auto force_unnormalized = 1u << 15;
    constexpr auto edge_xy = 2u | (2u << 3);
    constexpr auto reduction = 3u << 29;
    constexpr auto filters = (3u << 26) | (15u << 20);
    constexpr auto bias = 0x3fffu;
    return (words[0] & (reduction | force_unnormalized | 63u)) == (force_unnormalized | edge_xy) &&
           !(words[1] & 0xfffu) && !(words[2] & (filters | bias));
}

inline bool Take(std::string_view& text, std::string_view prefix) {
    if (!text.starts_with(prefix)) return false;
    text.remove_prefix(prefix.size());
    return true;
}

inline bool Number(std::string_view& text, int& value) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{}) return false;
    text.remove_prefix(static_cast<std::size_t>(parsed.ptr - text.data()));
    return true;
}

inline bool Name(std::string_view& text, std::string_view prefix, std::string& result) {
    const auto start = text;
    int index;
    if (!Take(text, prefix) || !Number(text, index) || index < 0) return false;
    result = start.substr(0, start.size() - text.size());
    return true;
}

struct Tap {
    std::string dst, image, sampler, x, y, dims;
    std::string_view offset{};
};

// Accept a single SPIRV-Cross assignment and optional literal texture
// offset. Leave explicit LOD, bias, gradients, arrays and comparisons alone.
inline bool ParseTap(std::string_view text, Tap& tap) {
    std::string dim_y;
    if (!Name(text, "_", tap.dst) || !Take(text, " = ") || !Name(text, "fs_img", tap.image) ||
        !Take(text, ".sample(") || !Name(text, "fs_samp", tap.sampler) || !Take(text, ", float2(") ||
        !Name(text, "_", tap.x) || !Take(text, " / float(") || !Name(text, "_", tap.dims) ||
        !Take(text, ".x), ") || !Name(text, "_", tap.y) || !Take(text, " / float(") ||
        !Name(text, "_", dim_y) || dim_y != tap.dims || !Take(text, ".y))")) return false;
    const auto rest = text;
    if (Take(text, ", int2(")) {
        int u, v;
        if (!Number(text, u) || !Take(text, ", ") || !Number(text, v) || !Take(text, ")") ||
            u < -8 || u > 7 || v < -8 || v > 7) return false;
        tap.offset = rest.substr(0, rest.size() - text.size());
    }
    return text == ");";
}

inline int SamplerSlot(std::string_view declaration, const Tap& tap) {
    if (declaration.find("texture2d<float> " + tap.image + " [[texture(") == std::string_view::npos) return -1;
    const std::string field = "sampler " + tap.sampler + " [[sampler(";
    const auto start = declaration.find(field);
    if (start == std::string_view::npos) return -1;
    auto rest = declaration.substr(start + field.size());
    int index;
    return Number(rest, index) && rest.starts_with(")]]") && index >= 0 && index < 16 ? index : -1;
}

// The generated valid-image branch must guard both dimensions and the tap.
// Match this canonical block as a unit. Unsupported translations use the original.
inline bool Canonical(std::string_view prefix, const Tap& tap, const std::string& indent) {
    if (indent.size() < 4 || indent.size() > 48 || !indent.ends_with("    ")) return false;
    const auto base = indent.substr(4);
    const auto start = prefix.rfind("uint4 " + tap.dims + ";\n");
    if (start == std::string_view::npos || prefix.size() - start > 1000) return false;
    const std::string head = "uint4 " + tap.dims + ";\n" + base + "if (";
    auto guard = prefix.substr(start);
    std::string predicate;
    if (!Take(guard, head) || !Name(guard, "_", predicate) ||
        prefix.find("bool " + predicate + " = (push_data.valid_images.") == std::string_view::npos ||
        prefix.find("float " + tap.x + " = ") == std::string_view::npos ||
        prefix.find("float " + tap.y + " = ") == std::string_view::npos) return false;
    const std::string clause = ")\n" + base + "{\n" + indent;
    return guard == clause + tap.dims + " = uint4(uint2(" + tap.image + ".get_width(0u), " +
           tap.image + ".get_height(0u)), 0u, 0u);\n" + base + "}\n" + base + "else\n" +
           base + "{\n" + indent + tap.dims + " = uint4(0u);\n" + base + "}\n" + base +
           "float4 " + tap.dst + ";\n" + base + "if (" + predicate + clause;
}

// Do not copy or parse general fragment shaders on a cold pipeline build.
// The generated marker also prevents re-entry if the alternative Build fails.
inline bool Candidate(std::string_view view) {
    constexpr std::string_view sample = ".sample(fs_samp";
    if (view.size() > 98304 || view.find("armgt_pixel") != view.npos ||
        view.find("constant AuxData& push_data [[buffer(0)]]") == view.npos) return false;
    std::size_t next = 0;
    for (unsigned i = 0; i < 8; ++i) {
        const auto start = view.find(sample, next);
        if (start == view.npos) return false;
        next = start + sample.size();
    }
    return true;
}

// Keep coverage narrow. This runs once when a cached or new fragment is
// materialized for Metal, never in the per-draw path or in the persistent cache.
inline std::uint32_t Patch(std::string& source) {
    constexpr std::string_view aux =
        "struct AuxData\n{\n    float xoffset;\n    float yoffset;\n"
        "    float xscale;\n    float yscale;\n    uint4 buf_offsets0;\n"
        "    uint4 buf_offsets1;\n    uint2 buf_offsets2;\n    uint2 valid_buffers;\n    uint2 valid_images;\n";
    constexpr std::string_view sample = ".sample(fs_samp";
    const std::string_view view = source;
    if (!Candidate(view)) return 0;
    const auto layout = view.find(aux);
    const auto frag = view.find("\nfragment ");
    if (layout == view.npos || frag == view.npos || layout >= frag ||
        !view.substr(layout + aux.size()).starts_with("};\n")) return 0;
    const auto open = view.find("\n{\n", frag);
    if (open == view.npos || view.find("\nfragment ", frag + 1) != view.npos) return 0;
    const auto decl = view.substr(frag, open - frag);
    if (decl.find("constant AuxData& push_data [[buffer(0)]]") == decl.npos) return 0;

    struct Replacement {
        std::size_t start, size;
        std::string code;
    };
    std::vector<Replacement> edits;
    std::array<unsigned, 16> taps{};
    std::uint32_t mask = 0;
    for (auto pos = view.find(sample, open); pos != view.npos; pos = view.find(sample, pos + sample.size())) {
        const auto line = view.rfind('\n', pos) + 1;
        const auto start = view.find_first_not_of(' ', line);
        const auto end = view.find('\n', pos);
        if (start == view.npos || end == view.npos || start > pos || end - start > 256) continue;
        const auto assignment = view.substr(start, end - start);
        Tap tap{};
        if (!ParseTap(assignment, tap)) continue;
        const auto slot = SamplerSlot(decl, tap);
        const std::string indent{view.substr(line, start - line)};
        if (slot < 0 || !Canonical(view.substr(open, start - open), tap, indent)) continue;
        if (edits.size() >= 32) return 0;
        const auto bit = 1u << slot;
        ++taps[slot];
        mask |= bit;
        const auto xy = "float2(" + tap.x + ", " + tap.y + ")";
        auto code = "if ((push_data.armgt_pixel_samplers.x & " + std::to_string(bit) + "u) != 0u";
        // At texel boundaries normalized division may change the nearest texel.
        // Leave 1/16 texel on either side, well above the float rounding
        // error at the magnitude limit. Larger or nonfinite values fall back.
        code += " && all(abs(" + xy + ") < 32768.0f) && all(abs(fract(" + xy + ") - 0.5f) <= 0.4375f)";
        code += ")\n" + indent + "{\n" + indent + "    " + tap.dst + " = " +
                tap.image + ".sample(armgt_pixel, " + xy + std::string(tap.offset) +
                ");\n" + indent + "}\n" + indent + "else\n" + indent + "{\n" + indent +
                "    " + std::string(assignment) + "\n" + indent + "}";
        edits.push_back({start, assignment.size(), std::move(code)});
    }
    if (edits.size() < 8 || *std::max_element(taps.begin(), taps.end()) < 4) return 0;
    for (auto i = edits.rbegin(); i != edits.rend(); ++i)
        source.replace(i->start, i->size, i->code);
    source.insert(open + 3, "    constexpr sampler armgt_pixel(coord::pixel, address::clamp_to_edge, filter::nearest);\n");
    source.insert(layout + aux.size(), "    uint2 armgt_pixel_samplers;\n");
    return mask;
}

} // namespace armgt::metal::pixels
