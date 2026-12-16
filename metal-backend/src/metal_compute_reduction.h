#pragma once
// Lower a generated scratch-backed reduction only after proving the tile layout.
// A threadgroup writes a complete tile of register tuples to private storage.
// A single lane per XY slice folds in the rest of that slice, then only the
// origin folds these partials. Distribute the initial tiles across the GPU,
// preserving the actual two folds and their exact guest floating-point order.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace armgt::metal::reduction {
using Dimensions = std::array<std::uint32_t, 3>;
struct Shape {
    Dimensions lanes{};
    std::uint32_t bytes{}, scratch_slot{}, mask{};
};
struct Kernels {
    Shape shape;
    std::string start, finish;
};
namespace detail {
using View = std::string_view;
struct Cursor {
    View s;
    bool take(View part) {
        if (!s.starts_with(part)) return false;
        s.remove_prefix(part.size());
        return true;
    }
    bool integer(std::uint32_t& v) {
        const auto p = s.data();
        const auto r = std::from_chars(p, p + s.size(), v);
        if (r.ec != std::errc{}) return false;
        s.remove_prefix(static_cast<std::size_t>(r.ptr - p));
        return true;
    }
    bool temp(View& v) {
        if (!s.starts_with('_')) return false;
        auto n = s.find_first_not_of("0123456789", 1);
        if (n == 1) return false;
        v = s.substr(0, n);
        s.remove_prefix(v.size());
        return true;
    }
};
inline std::size_t FindToken(View s, View token, std::size_t begin = 0) {
    if (begin > s.size() || token.size() > s.size() - begin) return View::npos;
    if (token.size() < 4) return s.find(token, begin);
    const auto tail = s.size() - token.size() + 1;
    // Generated shader text contains long runs of spaces, digits and SSA
    // punctuation. Anchor on the first distinctive token byte, then verify all.
    auto anchor = token.find_first_not_of(" _().0123456789<=>"
                                          "uint"
                                          "float"
                                          "true"
                                          "false");
    if (anchor == View::npos) anchor = 0;
    while (begin < tail) {
        const auto* p =
            static_cast<const char*>(std::memchr(s.data() + begin + anchor, token[anchor], tail - begin));
        if (!p) break;
        const auto pos = static_cast<std::size_t>(p - s.data()) - anchor;
        if (!std::memcmp(s.data() + pos, token.data(), token.size())) return pos;
        begin = pos + 1;
    }
    return View::npos;
}
inline bool unique(View s, View token) {
    auto p = FindToken(s, token);
    return p != View::npos && FindToken(s, token, p + token.size()) == View::npos;
}
inline void replace(std::string& str, View from, View to) {
    const auto p = str.find(from);
    if (p != std::string::npos) str.replace(p, from.size(), to);
}
// Permit only side-effect-free operations in the distributed phase.
// Unknown calls and pointer operations require the original dispatch.
inline bool PureCalls(View prefix) {
    constexpr View id = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.";
    for (std::size_t i = 0; (i = prefix.find('(', i)) != View::npos; ++i) {
        if (!i) continue;
        auto t = prefix.find_last_not_of(" \t\r\n", i - 1);
        if (t == View::npos) continue;
        if (prefix[t] == '>') {
            const auto open = prefix.rfind('<', t);
            if (open == View::npos || !prefix.substr(0, open).ends_with("as_type")) return false;
            continue;
        }
        auto p = prefix.find_last_not_of(id, t);
        if (p == t) continue;
        const View name = prefix.substr(p + 1, t - p);
        if (name == "if" || name == "for" || name == "while" || name == "uint" || name == "int" ||
            name == "float" || name == "float2" || name == "float3" || name == "float4" || name == "fma" ||
            name == "floor" || name == "abs" || name == "level" || name == "rsqrt" || name == "rint" ||
            name == "extract_bits")
            continue;
        if (name.starts_with("cs_img") && name.ends_with(".sample")) {
            auto slot = name.substr(6, name.size() - 13);
            if (!slot.empty() && slot.find_first_not_of("0123456789") == View::npos) continue;
        }
        return false;
    }
    return true;
}
// Skip non-structural source runs. In single-Block mode the first
// opening brace must pair with the very last closing brace.
inline bool Balanced(View body, bool single) {
    if (single && (!body.starts_with('{') || !body.ends_with('}'))) return false;
    std::size_t depth = 0;
    auto open = body.find('{'), close = body.find('}');
    while (open != View::npos || close != View::npos) {
        if (open < close) {
            ++depth;
            open = body.find('{', open + 1);
        } else {
            if (!depth) return false;
            --depth;
            if (!depth && single) return close + 1 == body.size();
            close = body.find('}', close + 1);
        }
    }
    return !depth;
}
// Only SSA temporaries and size references may be assigned before the
// scratch stores. Each read of an argument must be a value expression.
inline bool PurePrefix(View source, View frozen) {
    if (!PureCalls(source) || FindToken(source, "ssbo_shmem.data") != View::npos) return false;
    if (!Balanced(source, false)) return false;
    for (View disallowed : {"++", "--", "threadgroup", "volatile", "&ssbo_", ".write(", "return", "discard",
                            "atomic_", "[[", "*=", "/=", "+=", "-=", "^=", "|=", "&=", "<<=", ">>="})
        if (FindToken(source, disallowed) != View::npos) return false;
    for (std::size_t i = 0; (i = source.find('=', i)) != View::npos; ++i) {
        if (!i || i + 1 >= source.size()) return false;
        if (source[i + 1] == '=' || source[i - 1] == '!' || source[i - 1] == '=' || source[i - 1] == '>' ||
            source[i - 1] == '<')
            continue;
        if (source[i - 1] != ' ' || source[i + 1] != ' ') return false;
        auto p =
            source.find_last_not_of("_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", i - 2);
        if (p == View::npos) return false;
        const auto lhs = source.substr(p + 1, i - 2 - p);
        if (lhs.starts_with("ssbo_") && lhs.ends_with("BufferSize")) {
            if (i >= frozen.size()) return false;
            continue;
        }
        Cursor id{lhs};
        View temp;
        if (!id.temp(temp) || !id.s.empty()) return false;
        // A projected prologue may share immutable SSA values, never mutable ones.
        if (i >= frozen.size() && FindToken(frozen, std::string(lhs) + " = ") != View::npos) return false;
    }
    return true;
}
inline bool Block(View body) {
    return Balanced(body, true);
}
} // namespace detail
[[nodiscard]] inline std::optional<Kernels> Lower(std::string_view text, std::string_view entry) {
    using namespace detail;
    constexpr View barrier = "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);";
    constexpr View linear = " = (extract_bits(gl_LocalInvocationID.z, 0u, 24u) * ";
    constexpr View builtin =
        "uint3 gl_WorkGroupID [[threadgroup_position_in_grid]], uint3 gl_NumWorkGroups [[threadgroups_per_grid]], uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]])";
    if (text.size() > 512 * 1024 || entry != "main0" ||
        FindToken(text, " ssbo_shmem [[buffer(") == View::npos || FindToken(text, linear) == View::npos)
        return {};
    if (text.find(char(0)) != View::npos || !unique(text, "kernel void ") || !unique(text, linear) ||
        !unique(text, builtin))
        return {};
    for (View unsafe : {"threadgroup ", "simd_", "simdgroup", "atomic_", "goto ", "return", "discard",
                        "armgt_split_", "/*", "//", ".write(", "asm(", "_barrier_and_"})
        if (FindToken(text, unsafe) != View::npos) return {};
    const auto fn = FindToken(text, "kernel void main0(");
    if (fn == View::npos || text.find('#', fn) != View::npos || text.substr(0, fn).find("}\n") != View::npos)
        return {};
    const auto body_start = FindToken(text, "\n{\n", fn);
    if (body_start == View::npos) return {};
    const View sig = text.substr(fn, body_start - fn);
    if (!sig.ends_with(builtin) || !unique(sig, " ssbo_shmem [[buffer(") ||
        !unique(sig, "constant uint* spvBufferSizeConstants [[buffer(25)]]") ||
        !unique(sig, "constant AuxData& push_data [[buffer(0)]]"))
        return {};
    // No implicit arguments whose meaning changes with physical dimensions.
    auto args = sig.substr(0, sig.size() - builtin.size());
    for (std::size_t i = 0; (i = FindToken(args, "[[", i)) != View::npos; i += 2) {
        auto tag = args.substr(i);
        if (!tag.starts_with("[[buffer(") && !tag.starts_with("[[texture(") && !tag.starts_with("[[sampler("))
            return {};
    }
    Shape plan;
    Cursor arg{sig.substr(FindToken(sig, " ssbo_shmem [[buffer("))};
    if (!arg.take(" ssbo_shmem [[buffer(") || !arg.integer(plan.scratch_slot) || !arg.take(")]]") ||
        plan.scratch_slot == 0 || plan.scratch_slot >= 25)
        return {};
    auto body = text.substr(body_start + 3);
    while (body.ends_with('\n'))
        body.remove_suffix(1);
    auto first = FindToken(body, barrier);
    if (first == View::npos || FindToken(body, "barrier(") != first + View("threadgroup_").size()) return {};
    auto second = FindToken(body, barrier, first + barrier.size());
    if (second == View::npos ||
        FindToken(body, "barrier(", first + barrier.size()) != second + View("threadgroup_").size() ||
        FindToken(body, "barrier(", second + barrier.size()) != View::npos)
        return {};
    const auto first_part = body.substr(0, first);
    const auto addr = first_part.rfind("    uint ", FindToken(first_part, linear));
    const auto load = FindToken(first_part, ".data[");
    if (addr == View::npos || load == View::npos || load >= addr) return {};
    const auto frozen_end = first_part.rfind('\n', load);
    if (frozen_end == View::npos) return {};
    const View frozen = first_part.substr(0, frozen_end + 1);
    if (frozen.find_first_of("{}") != View::npos || FindToken(frozen, ".sample(") != View::npos ||
        !unique(frozen, "constant uint& ssbo_shmemBufferSize = spvBufferSizeConstants[" +
                            std::to_string(plan.scratch_slot) + "];"))
        return {};
    const auto prefix = first_part.substr(0, addr);
    if (!PurePrefix(prefix, frozen)) return {};
    if (FindToken(prefix, "gl_LocalInvocationID") == View::npos) return {};
    Cursor c{first_part.substr(addr)};
    View lane, stride, base, limit, pred;
    std::uint32_t area = 0, width = 0, shift = 0;
    if (!c.take("    uint ") || !c.temp(lane) || !c.take(linear) || !c.integer(area) ||
        !c.take("u) + ((extract_bits(gl_LocalInvocationID.y, 0u, 24u) * ") || !c.integer(width) ||
        !c.take("u) + gl_LocalInvocationID.x);\n    uint ") || !c.temp(stride) || !c.take(" = ") ||
        !c.take(lane) || !c.take(" << ") || !c.integer(shift) || !c.take("u;\n    uint ") || !c.temp(base) ||
        !c.take(
            " = ((gl_WorkGroupID.x + (gl_WorkGroupID.y * gl_NumWorkGroups.x)) + (gl_WorkGroupID.z * (gl_NumWorkGroups.x * gl_NumWorkGroups.y))) * ") ||
        !c.integer(plan.bytes) || !c.take("u;\n"))
        return {};
    if (!area || area > 1024 || !width || area % width || shift < 2 || shift > 8 || !plan.bytes ||
        plan.bytes > (1u << 16) || plan.bytes % (area << shift))
        return {};
    const auto intro = first_part.substr(addr, first_part.size() - c.s.size() - addr);
    const auto z = plan.bytes / (area << shift);
    if (z < 2 || area * z > 1024) return {};
    plan.lanes = {width, area / width, z};
    std::string restore;
    std::unordered_set<View> outputs;
    for (std::uint32_t off = 0; off < (1u << shift); off += 4) {
        const auto indexStart = c.s;
        View index, word, mask;
        if (!c.take("    uint ") || !c.temp(index) || !c.take(off ? " = ((" : " = (") || !c.take(stride))
            return {};
        if (off && (!c.take(" + ") || !c.take(std::to_string(off)) || !c.take("u)"))) return {};
        if (!c.take(" + ") || !c.take(base) || !c.take(") >> 2u;\n")) return {};
        if (!off &&
            (!c.take("    uint ") || !c.temp(limit) || !c.take(" = (ssbo_shmemBufferSize - 0) / 4;\n")))
            return {};
        restore += indexStart.substr(0, indexStart.size() - c.s.size());
        if (!c.take("    if ((") || !c.take(index) || !c.take(" < ") || !c.take(limit) || !c.take(") && ") ||
            !c.temp(mask) || !c.take(")\n    {\n        ssbo_shmem.data[") || !c.take(index) ||
            !c.take("] = ") || !c.temp(word) || !c.take(";\n    }\n"))
            return {};
        if (!off) pred = mask;
        if (mask != pred || !outputs.insert(word).second ||
            !unique(prefix, "    uint " + std::string(word) + ";\n"))
            return {};
        restore += "    uint " + std::string(word) + " = ((" + std::string(index) + " < " +
                   std::string(limit) + ") && " + std::string(pred) + ") ? ssbo_shmem.data[" +
                   std::string(index) + "] : 0u;\n";
    }
    if (c.s != "    ") return {};
    const auto pattern = "    bool " + std::string(pred) + " = (push_data.valid_buffers.x & ";
    auto mark = FindToken(frozen, pattern);
    if (mark == View::npos || !unique(frozen, pattern)) return {};
    Cursor valid{frozen.substr(mark + pattern.size())};
    if (!valid.integer(plan.mask) || !std::has_single_bit(plan.mask) || !valid.take("u) != 0u;\n")) return {};
    // Prove only x=y=0 can reach any code after the first barrier. Compress
    // this mask into one thread per slice so the final barrier is uniform.
    auto remaining = body.substr(first + barrier.size());
    Cursor guard{remaining};
    View g;
    if (!guard.take("\n    bool ") || !guard.temp(g) ||
        !guard.take(" = !((0u != gl_LocalInvocationID.x) || (0u != gl_LocalInvocationID.y));\n    if (") ||
        !guard.take(g) || !guard.take(")\n    ") || !guard.s.ends_with("\n}"))
        return {};
    const auto outer = guard.s.substr(0, guard.s.size() - 2);
    if (!Block(outer) || FindToken(outer, barrier) == View::npos) return {};
    const auto last = outer.substr(FindToken(outer, barrier) + barrier.size());
    Cursor final{last};
    if (!final.take("\n        if (") || !final.take(g) ||
        !final.take(" && (0u == gl_LocalInvocationID.z))\n        ") || !final.s.ends_with("\n    }") ||
        !Block(final.s.substr(0, final.s.size() - 6)))
        return {};
    if (intro.empty() || !intro.ends_with("u;\n")) return {};
    auto header = std::string(text.substr(0, body_start + 3));
    for (auto name : {"gl_WorkGroupID", "gl_NumWorkGroups", "gl_LocalInvocationID"})
        replace(header, name, "armgt_split_" + std::string(name));
    auto map = "    uint3 gl_WorkGroupID = uint3(0u);\n    uint3 gl_NumWorkGroups = uint3(1u);\n";
    // Runtime checks require exactly one direct, zero-origin workgroup.
    auto start =
        header + map +
        "    uint3 gl_LocalInvocationID = uint3(armgt_split_gl_LocalInvocationID.xy, armgt_split_gl_WorkGroupID.z);\n";
    start.append(first_part);
    start += "}\n";
    auto finish =
        header + map + "    uint3 gl_LocalInvocationID = uint3(0u,0u,armgt_split_gl_LocalInvocationID.x);\n";
    finish.append(frozen);
    finish.append(intro);
    finish.append(restore);
    finish += "    bool " + std::string(g) + " = true;\n";
    finish.append(outer.substr(1, outer.size() - 2));
    finish += "}\n";
    return Kernels{plan, std::move(start), std::move(finish)};
}
} // namespace armgt::metal::reduction
