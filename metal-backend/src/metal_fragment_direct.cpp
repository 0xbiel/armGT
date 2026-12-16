#include "metal_fragment_direct.h"
#include "metal_raster_shader.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace armgt::metal::pair {
namespace {
using Text = std::string_view;
using Num = std::uint32_t;

constexpr std::size_t kMin = 35000, kMax = 256 * 1024;
constexpr Num kMaxIdentifier = 65535;
constexpr Text kOutput = "    float4 frag_color0 [[color(0)]];\n";
constexpr Text kExtra = "    float4 frag_color1 [[color(1)]];\n";
constexpr Text kEntry = "fragment main0_out main0(";
constexpr Text kReturn = "return out;";
constexpr Text kOpening = "\n{\n    main0_out out = {};\n";
constexpr Text kPragma = "#pragma clang diagnostic ignored \"-Wmissing-prototypes\"\n\n";
constexpr Text kIncludes = "#include <metal_stdlib>\n#include <simd/simd.h>\n\nusing namespace metal;\n";
constexpr Text kBasic = "#include <metal_stdlib>\nusing namespace metal;\n";
constexpr Num kRaster = 2u << 24;

bool Digit(char c) {
    return c >= '0' && c <= '9';
}
bool Word(char c) {
    return Digit(c) || c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool Number(Text s, Num& id) {
    if (s.empty() || !Digit(s[0]) || (s.size() > 1 && s.front() == '0')) return false;
    const auto [end, ec] = std::from_chars(s.begin(), s.end(), id);
    return ec == std::errc{} && end == s.end() && id <= kMaxIdentifier;
}

Text Trim(Text s) {
    const auto start = s.find_first_not_of(" \n");
    if (start == Text::npos) return {};
    return s.substr(start, s.find_last_not_of(" \n") - start + 1);
}

bool Once(Text s, Text part) {
    const auto p = s.find(part);
    return p != Text::npos && s.find(part, p + part.size()) == Text::npos;
}

bool Allowed(const Input& in) {
    if (in.source.size() < kMin || in.source.size() > kMax || in.entry != "main0" || in.kind != kRaster ||
        (in.outputs != 1 && in.outputs != 3) || (in.flags & ~1u) || in.bindings.size() > 512)
        return false;
    for (const auto& b : in.bindings) {
        if ((b.flags & ~11u) || b.kind > 6 || (!(b.flags & 1) && b.sampler)) return false;
    }
    return true;
}

bool SameAbi(const Input& a, const Input& b) {
    return a.entry == b.entry && a.kind == b.kind && a.flags == b.flags &&
           std::ranges::equal(a.bindings, b.bindings);
}

bool ValidText(Text source, bool vertex = false) {
    if (source.starts_with(kPragma)) source.remove_prefix(kPragma.size());
    if (source.starts_with(kIncludes))
        source.remove_prefix(kIncludes.size());
    else if (source.starts_with(kBasic))
        source.remove_prefix(kBasic.size());
    else
        return false;
    constexpr auto safe = [] {
        std::array<bool, 128> yes{};
        for (char c = 'A'; c <= 'Z'; ++c)
            yes[c] = true;
        for (char c = 'a'; c <= 'z'; ++c)
            yes[c] = true;
        for (char c = '0'; c <= '9'; ++c)
            yes[c] = true;
        yes['_'] = true;
        for (const char c : Text(" \n{}();,[].<>+*/=!|&^?:%~-"))
            yes[c] = true;
        return yes;
    }();
    // Test disallowed tokens in the same pass as ASCII and delimiter checks.
    // A two-byte table limits full comparisons to candidates only.
    static constexpr Text words[]{"//",
                                  "/*",
                                  "*/",
                                  "__",
                                  "??",
                                  "%:",
                                  "%>",
                                  "<%",
                                  "<:",
                                  ":>",
                                  "->",
                                  "armgt",
                                  "atomic_",
                                  "access::write",
                                  "access::read_write",
                                  ".write(",
                                  "threadgroup ",
                                  "function_constant",
                                  "main0_out&",
                                  "main0_out*",
                                  "asm(",
                                  "host_name",
                                  "namespace ",
                                  "extern ",
                                  "vertex ",
                                  "kernel ",
                                  "stitchable",
                                  "visible_function_table",
                                  "intersection_function_table",
                                  "early_fragment_tests"};
    static_assert(std::size(words) <= 32);
    static constexpr auto first = [] {
        std::array<Num, 128 * 128> table{};
        for (unsigned i = 0; i < std::size(words); ++i)
            table[(words[i][0] << 7) | words[i][1]] |= Num(1) << i;
        return table;
    }();
    unsigned prev = 0;
    std::array<char, 256> expected;
    std::size_t level = 0;
    for (std::size_t i = 0; i < source.size(); ++i) {
        const auto ch = static_cast<unsigned char>(source[i]);
        if (ch >= safe.size() || !safe[ch]) return false;
        for (Num mask = first[prev | ch]; mask; mask &= mask - 1) {
            const auto word = words[std::countr_zero(mask)];
            if (vertex && word == "vertex ") continue;
            // SPIRV-Cross emits a fixed banner before its global findLSB
            // helper. Match only the complete physical line in the header.
            // The exact annotation remains in both compared sources.
            if (!vertex && word == "//" && !level && (i == 1 || (i >= 2 && source[i - 2] == '\n')) &&
                source.substr(i - 1).starts_with("// Implementation of the GLSL findLSB() function\n"))
                continue;
            if (source.substr(i - 1).starts_with(word)) return false;
        }
        if (ch == '{' || ch == '[' || ch == '(') {
            if (level == expected.size()) return false;
            expected[level++] = ch == '{' ? '}' : ch == '[' ? ']' : ')';
        } else if (ch == '}' || ch == ']' || ch == ')') {
            if (!level || expected[--level] != ch) return false;
        }
        prev = static_cast<unsigned>(ch) << 7;
    }
    return !level;
}

struct Signature {
    Text header, args, body;
};

bool Attribute(Text attr) {
    for (const auto builtin : {"stage_in", "position", "front_facing", "sample_id",
                               "thread_index_in_simdgroup", "sample_mask", "point_coord"}) {
        if (attr == builtin) return true;
    }
    for (const Text label : {"texture(", "buffer(", "sampler("}) {
        if (attr.starts_with(label) && attr.ends_with(")")) {
            Num id{};
            return Number(attr.substr(label.size(), attr.size() - label.size() - 1), id) && id < 128;
        }
    }
    return false;
}

std::optional<Signature> Parse(Text source, bool both) {
    const auto pos = source.find(kEntry);
    if (pos == Text::npos || !pos || source[pos - 1] != '\n' || pos > 8192 ||
        source.find("fragment ") != pos || !Once(source, "fragment ") ||
        !Once(source, "main0_out out = {};") || !Once(source, "struct main0_out\n{\n") ||
        !source.ends_with("\n}\n\n"))
        return {};
    const auto start = pos + kEntry.size();
    const auto end = source.find('\n', start);
    if (end == Text::npos || end > 8192 || end <= start || source[end - 1] != ')' ||
        !source.substr(end).starts_with(kOpening))
        return {};
    Signature out{source.substr(0, pos), source.substr(start, end - start - 1), source.substr(end)};
    std::string outputs = "struct main0_out\n{\n";
    outputs += kOutput;
    if (both) outputs += kExtra;
    outputs += "};\n";
    const auto outputPos = out.header.find(outputs);
    if (outputPos == Text::npos || !Once(out.header, kOutput) || !Once(out.header, "main0_out") ||
        !Once(out.body, "main0_out") || out.header.substr(0, outputPos).find("color(") != Text::npos ||
        out.header.substr(outputPos + outputs.size()).find("color(") != Text::npos ||
        !Once(out.header, "[[color(0)]]") || (both && !Once(out.header, kExtra)) ||
        (!both && source.find("frag_color1") != Text::npos) || out.body.size() < kMin ||
        out.body.find(kReturn) == Text::npos || out.body.find("[[color(") != Text::npos ||
        out.body.find("out.frag_color0") == Text::npos)
        return {};
    auto rest = out.args;
    unsigned count = 0, stage = 0;
    std::set<Text> attributes, names;
    while (!rest.empty()) {
        if (++count > 96) return {};
        auto comma = rest.find(", ");
        Text decl = rest.substr(0, comma);
        const auto brackets = decl.find(" [[");
        if (brackets == Text::npos || !decl.ends_with("]]") || decl.size() <= brackets + 5) return {};
        auto attr = decl.substr(brackets + 3, decl.size() - brackets - 5);
        if (!Attribute(attr) || !attributes.insert(attr).second) return {};
        stage += attr == "stage_in";
        auto raw = decl.substr(0, brackets);
        for (auto c : raw)
            if (!Word(c) && Text("<>*& ").find(c) == Text::npos) return {};
        if (raw.find("device ") != Text::npos && !raw.starts_with("const device ")) return {};
        auto space = raw.rfind(' ');
        if (!space || space == Text::npos) return {};
        auto name = raw.substr(space + 1);
        if (name.empty() || Digit(name.front()) || !std::ranges::all_of(name, Word) || name == "r" ||
            !names.insert(name).second)
            return {};
        if (comma == Text::npos) break;
        rest.remove_prefix(comma + 2);
        if (rest.empty()) return {};
    }
    if (stage != 1) return {};
    return out;
}

// Locate whole numbered identifiers. Suffixes are preserved byte-for-byte.
// A compacted token must not touch a literal, builtin or user-named object.
template <class Fn> bool Identifiers(Text s, Fn&& fn) {
    for (std::size_t i = 0; i < s.size();) {
        i = s.find('_', i);
        if (i == Text::npos) break;
        if ((i && Word(s[i - 1])) || i + 1 == s.size() || !Digit(s[i + 1])) {
            ++i;
            continue;
        }
        std::size_t j = i + 1;
        while (j < s.size() && Digit(s[j]))
            ++j;
        Num id{};
        if ((j < s.size() && Word(s[j]) && s[j] != '_') || !Number(s.substr(i + 1, j - i - 1), id) || !id ||
            !fn(i, j, id))
            return false;
        i = j;
    }
    return true;
}

// Only a straight-line export suffix and a self-contained conditional discard
// can enter the helper's final conditional. No crossing scopes or loop exits.
bool Tail(Text s) {
    unsigned branch = 0;
    for (; !s.empty();) {
        auto p = s.find('\n');
        Text line = Trim(s.substr(0, p));
        if (line.empty()) break;
        if (branch == 1 && line == "{")
            branch = 2;
        else if (branch == 2 && line == "discard_fragment();")
            branch = 3;
        else if (branch == 3 && line == "}")
            branch = 0;
        else if (branch)
            return false;
        else if (line.starts_with("if (") && line.ends_with(")") && line.find_first_of("{};") == Text::npos)
            branch = 1;
        else {
            if (!line.ends_with(";") || line.find(';') != line.size() - 1 ||
                line.find_first_of("{}") != Text::npos || line.find(" = ") == Text::npos)
                return false;
            bool allowed = false;
            for (const Text prefix :
                 {"float _", "float4 _", "uint _", "int _", "bool _", "out.frag_color0", "out.frag_color1"}) {
                if (line.starts_with(prefix)) allowed = true;
            }
            if (!allowed) return false;
        }
        if (p == Text::npos) return false;
        s.remove_prefix(p + 1);
    }
    return branch == 0 && Trim(s).empty();
}

struct Projection {
    std::string stripped;
    std::array<Num, 7> removed{};
    std::array<Text, 9> deleted{};
    std::array<Num, 2> attrs{};
    Text prefix;
};

// Permit only pure generated expressions using the incoming varyings, constant
// data, ordinary numeric operators and side-effect-free Metal intrinsics.
// Any unknown dependency remains on the normal path.
bool Exclusive(Text expr, std::set<Num>& needed, std::set<Num>& attrs) {
    if (expr.empty() || expr.find_first_of("{};") != Text::npos || expr.find("++") != Text::npos ||
        expr.find("--") != Text::npos)
        return false;
    for (std::size_t i = 0; i < expr.size();) {
        // Comparisons can select numeric expressions. Assignment cannot.
        if (expr[i] == '=') {
            if (i && Text("!<>").find(expr[i - 1]) != Text::npos && (i < 2 || expr[i - 2] != expr[i - 1])) {
                ++i;
                continue;
            }
            if (i + 1 < expr.size() && expr[i + 1] == '=') {
                i += 2;
                continue;
            }
            return false;
        }
        if (!Word(expr[i])) {
            ++i;
            continue;
        }
        const auto start = i;
        while (i < expr.size() && Word(expr[i]))
            ++i;
        const auto token = expr.substr(start, i - start);
        Num n{};
        if (Digit(token.front())) continue;
        if (token.front() == '_') {
            if (!Number(token.substr(1), n) || !n || needed.size() >= 64) return false;
            needed.insert(n);
        } else if (token.starts_with("fs_in_attr")) {
            if (!Number(token.substr(10), n) || n >= 64) return false;
            attrs.insert(n);
        } else {
            bool permitted = false;
            for (const Text word : {"uint", "float", "int", "as_type", "srt_flatbuf", "data", "in", "x", "y",
                                    "z", "w", "gl_FragCoord", "extract_bits", "min", "max", "precise"}) {
                if (word == token) permitted = true;
            }
            if (!permitted) return false;
        }
    }
    return true;
}

std::optional<Projection> Reduce(Text src) {
    const auto sig = Parse(src, true);
    if (!sig) return {};
    auto body = sig->body;
    if (std::count(body.begin(), body.end(), '\n') < 12) return {};
    const auto first = body.find("frag_color1"), last = body.rfind("frag_color1");
    if (first == Text::npos || first == last || body.find("frag_color1", first + 1) != last ||
        body.size() - last > 4096)
        return {};
    const auto ret = body.find(kReturn, last);
    if (ret == Text::npos) return {};
    Projection output;
    std::set<Num> need, defs, attrs;
    std::vector<std::pair<std::size_t, std::size_t>> dropped;
    auto stop = body.rfind('\n', ret);
    if (stop == Text::npos || !Trim(body.substr(stop + 1, ret - stop - 1)).empty()) return {};
    ++stop;
    unsigned writes = 0;
    for (unsigned j = 0; j < 42 && stop > 1; ++j) {
        auto pos = body.rfind('\n', stop - 2);
        if (pos == Text::npos || ret - pos > 8192) return {};
        ++pos;
        const auto end = stop;
        stop = pos;
        const auto line = Trim(body.substr(pos, end - pos));
        auto assign = line.find(" = ");
        if (assign == Text::npos) continue;
        const auto lhs = line.substr(0, assign);
        if (lhs == "out.frag_color1.x" || lhs == "out.frag_color1.y") {
            if (writes++ >= 2 || (writes == 1) != lhs.ends_with(".y")) return {};
        } else {
            auto split = lhs.find(' ');
            if (split == Text::npos || !lhs.substr(split + 1).starts_with("_")) continue;
            Num id{};
            if (!Number(lhs.substr(split + 2), id) || !need.contains(id)) continue;
            if (lhs.substr(0, split) != "uint" && lhs.substr(0, split) != "float") return {};
            if (defs.size() >= 7 || !defs.insert(id).second) return {};
            need.erase(id);
        }
        if (!line.ends_with(';') || line.size() <= assign + 4 ||
            !Exclusive(line.substr(assign + 3, line.size() - assign - 4), need, attrs))
            return {};
        dropped.emplace_back(pos, end);
        if (writes == 2 && need.empty()) break;
    }
    if (writes != 2 || !need.empty() || dropped.size() != 9 || defs.size() != 7 || attrs.size() != 2 ||
        *attrs.rbegin() != *attrs.begin() + 1 || stop < kMin || !Tail(body.substr(stop, ret - stop)))
        return {};
    std::copy(defs.begin(), defs.end(), output.removed.begin());
    std::copy(attrs.begin(), attrs.end(), output.attrs.begin());
    output.prefix = body.substr(0, stop);
    for (std::size_t i = 0; i < dropped.size(); ++i) {
        const auto [a, b] = dropped[i];
        output.deleted[i] = body.substr(a, b - a);
    }
    const auto header_size = src.size() - body.size();
    output.stripped.assign(src);
    for (const auto& [begin, end] : dropped)
        output.stripped.erase(header_size + begin, end - begin);
    output.stripped.erase(output.stripped.find(kExtra), kExtra.size());
    if (output.stripped.find("frag_color1") != Text::npos) return {};
    return output;
}

bool ScalarOrVector(Text type) {
    if (!type.empty() && type.back() >= '2' && type.back() <= '4') type.remove_suffix(1);
    return type == "float" || type == "int" || type == "uint" || type == "bool" || type == "half";
}

// Every renamed identifier is a generated declaration or a reference to
// a unique earlier declaration. Only digits in the generated names can
// change. The suffix and every other byte survive comparison.
std::string Normalize(Text source, const std::array<Num, 7>* removed) {
    struct Name {
        Num ordinal{};
        bool declared{}, copy{};
    };
    std::vector<Name> names(1024);
    std::string key;
    key.reserve(source.size());
    std::size_t at = 0;
    Num next = 1;
    const auto entry = source.find(kEntry);
    const auto end = source.find('\n', entry);
    if (entry == Text::npos || end == Text::npos) return {};
    bool valid = Identifiers(source, [&](std::size_t i, std::size_t j, Num id) {
        if (removed && std::binary_search(removed->begin(), removed->end(), id)) return false;
        Text following = source.substr(j);
        bool copy = following.starts_with("_copy");
        if (copy) following.remove_prefix(5);
        if (following.empty() || Word(following.front()) || following.front() == '(' || !i ||
            source[i - 1] == '.' || (i >= 2 && source.substr(i - 2, 2) == "::") ||
            (i >= 2 && (source[i - 1] == '+' || source[i - 1] == '-') &&
             Text("eEpP").find(source[i - 2]) != Text::npos))
            return false;
        std::size_t p = i;
        if (source[p - 1] == ' ') {
            --p;
            while (p && Word(source[p - 1]) && i - p <= 20)
                --p;
        }
        const Text prev = p < i ? source.substr(p, i - p - 1) : Text{};
        bool declaration =
            (i < entry &&
             (prev == "struct" || (prev == "uint" && source.substr(0, i).ends_with("\nconstant uint ") &&
                                   following.starts_with(" = ")))) ||
            (entry < i && i < end && source[i - 1] == ' ' && following.starts_with(" [[")) ||
            (i > end && ScalarOrVector(prev));
        if (id >= names.size()) names.resize(2 * id + 1);
        auto& name = names[id];
        auto& seen = copy ? name.copy : name.declared;
        if (seen == declaration) return false;
        seen = true;
        if (!name.ordinal) {
            if (next > 16384) return false;
            name.ordinal = next++;
        }
        key.append(source.substr(at, i + 1 - at));
        // '@' is forbidden in the input alphabet, providing token boundaries.
        key += '@';
        char digits[10];
        const auto written = std::to_chars(digits, digits + sizeof(digits), name.ordinal);
        key.append(digits, written.ptr);
        key += '@';
        at = j;
        return true;
    });
    if (!valid || next == 1) return {};
    key.append(source.substr(at));
    return key;
}

// Export removal cannot change code inspecting an output structure's layout,
// using it by reference, or loading one member through another.
bool OutputOnly(Text body) {
    std::size_t i = 0;
    unsigned writes = 0;
    while ((i = body.find("out", i)) != Text::npos) {
        const auto word = i;
        i += 3;
        if ((word && Word(body[word - 1])) || (i < body.size() && Word(body[i]))) continue;
        const auto p = body.rfind('\n', word), q = body.find('\n', word);
        if (p == Text::npos || q == Text::npos || q - p > 8192) return false;
        auto line = Trim(body.substr(p + 1, q - p - 1));
        if (line == "main0_out out = {};" || line == "return out;") continue;
        if (line.data() != body.data() + word || !line.starts_with("out.frag_color0")) {
            if (line.data() == body.data() + word && line.starts_with("out.frag_color1.")) continue;
            return false;
        }
        line.remove_prefix(Text("out.frag_color0").size());
        if (line.starts_with(".")) {
            line.remove_prefix(1);
            auto n = line.find_first_not_of("xyzwrgba");
            if (n < 1 || n > 4) return false;
            line.remove_prefix(n);
        }
        if (!line.starts_with(" = ")) return false;
        ++writes;
    }
    return writes > 0;
}

bool Dominates(Text prefix, Text token) {
    std::size_t cursor = 0;
    unsigned matches = 0;
    while ((cursor = prefix.find(token, cursor)) != Text::npos) {
        if (++matches > 16) return false;
        const auto start = cursor;
        cursor += token.size();
        if ((start && Word(prefix[start - 1])) || (cursor < prefix.size() && Word(prefix[cursor]))) continue;
        const auto line = prefix.rfind('\n', start);
        if (line == Text::npos || start - line > 8192) continue;
        const auto lhs = Trim(prefix.substr(line + 1, start - line - 1));
        if (!ScalarOrVector(lhs.substr(0, lhs.find(' '))) || lhs.find(" = ") == Text::npos ||
            lhs.find('?') != Text::npos || lhs.find("&&") != Text::npos || lhs.find("||") != Text::npos)
            continue;
        int depth = 0;
        for (char c : prefix.substr(cursor)) {
            if (c == '{') ++depth;
            if (c == '}' && --depth < 0) break;
        }
        if (depth >= 0) return true;
    }
    return false;
}

bool VisibleVarying(const Signature& fragment, const Projection& projection, Num attr, Text vertex) {
    const auto name = "fs_in_attr" + std::to_string(attr);
    const auto needle = name + " [[user(locn";
    const auto site = fragment.header.find(needle);
    if (site == Text::npos || !Once(fragment.header, needle)) return false;
    const auto start = fragment.header.rfind('\n', site), end = fragment.header.find(')', site);
    if (start == Text::npos || end == Text::npos) return false;
    const Text type = Trim(fragment.header.substr(start + 1, site - start - 1));
    // Keep the only admitted variable division in the floating-point domain.
    if (type != "float2" && type != "float3" && type != "float4") return false;
    if (vertex.empty()) return Dominates(projection.prefix, "in." + name);
    if (vertex.size() > 256 * 1024 || !ValidText(vertex, true) || !Once(vertex, "vertex ") ||
        !Once(vertex, "\nvertex main0_out main0("))
        return false;
    const auto anno = site + name.size() + 1;
    const auto location = fragment.header.substr(anno, end - anno + 1);
    const auto output = vertex.find("struct main0_out\n{\n");
    if (output == Text::npos) return false;
    const auto finish = vertex.find("\n};", output);
    if (finish == Text::npos || finish - output > 8192) return false;
    Text outputs = vertex.substr(output, finish - output);
    const auto member = outputs.find(location);
    if (member == Text::npos || !Once(outputs, location)) return false;
    auto begin = outputs.rfind('\n', member);
    if (begin == Text::npos) return false;
    auto decl = Trim(outputs.substr(begin + 1, member - begin - 1));
    const auto space = decl.find(' ');
    if (space == Text::npos || decl.substr(0, space) != type) return false;
    const auto symbol = decl.substr(space + 1);
    if (symbol.empty() || !std::ranges::all_of(symbol, Word)) return false;
    const auto field = "out." + std::string(symbol);
    const auto body = vertex.substr(finish);
    if (body.find(field + " = ") != Text::npos) return true;
    if (type.back() < '2' || type.back() > '4') return false;
    for (char channel : Text("xyzw").substr(0, type.back() - '0'))
        if (body.find(field + "." + channel + " = ") == Text::npos) return false;
    return true;
}

bool Consume(Text& s, Text token) {
    if (!s.starts_with(token)) return false;
    s.remove_prefix(token.size());
    return true;
}

bool TakeUInt(Text& s, Num& n) {
    if (s.empty() || !Digit(s.front())) return false;
    auto [end, ec] = std::from_chars(s.begin(), s.end(), n);
    if (ec != std::errc{} || (end - s.begin() > 1 && s.front() == '0')) return false;
    s.remove_prefix(end - s.begin());
    return Consume(s, "u");
}

bool ShiftInRange(Text expr) {
    // A nonnegative clamped subtraction bounds the shift for every input.
    Num top{}, floor{}, bias{}, cap{};
    if (!Consume(expr, "(") || !TakeUInt(expr, top) || !Consume(expr, " - min((max(_")) return false;
    auto comma = expr.find(", ");
    Num id{};
    if (comma == Text::npos || !Number(expr.substr(0, comma), id)) return false;
    expr.remove_prefix(comma + 2);
    if (!TakeUInt(expr, floor) || !Consume(expr, ") - ") || !TakeUInt(expr, bias) || !Consume(expr, "), ") ||
        !TakeUInt(expr, cap) || !Consume(expr, "))"))
        return false;
    return top < 32 && floor >= bias && top >= cap && !expr.empty() && expr.front() == ')';
}

constexpr Text kFlatAccess = "srt_flatbuf.data[";
bool FlatRead(Text source, Num& index) {
    if (!Consume(source, kFlatAccess)) return false;
    auto end = source.find(']');
    if (end == Text::npos) return false;
    auto value = source.substr(0, end);
    if (value.ends_with('u')) value.remove_suffix(1);
    return Number(value, index);
}

// Only a straight-line outer-scope SSA initializer can establish a lower
// bound. Consequently every path reaching the extra exports has already
// needed at least as many bytes, even on a later PSO reuse.
bool BoundEstablished(Text code, Num high, Flat flat) {
    if (code.find("goto") != Text::npos) return false;
    int depth = 0;
    bool direct = false;
    while (!code.empty()) {
        auto end = code.find('\n');
        if (end == Text::npos) return false;
        const auto line = Trim(code.substr(0, end));
        code.remove_prefix(end + 1);
        if (line.empty()) continue;
        if (depth == 1 && direct && line.ends_with(';') && line.find_first_of("?{}") == Text::npos &&
            line.find("&&") == Text::npos && line.find("||") == Text::npos &&
            line.find("sizeof") == Text::npos && line.find("alignof") == Text::npos &&
            line.find("decltype") == Text::npos) {
            const auto split = line.find(' ');
            const auto assign = line.find(" = ");
            Num local{};
            if (split != Text::npos && assign != Text::npos && assign >= split + 3 &&
                ScalarOrVector(line.substr(0, split)) && line[split + 1] == '_' &&
                Number(line.substr(split + 2, assign - split - 2), local)) {
                for (auto at = line.find(kFlatAccess, assign + 3); at != Text::npos;
                     at = line.find(kFlatAccess, at + 1)) {
                    Num n{};
                    if (!Word(line[at - 1]) && line[at - 1] != '.' && line[at - 1] != '&' &&
                        FlatRead(line.substr(at), n) && n >= high && (!flat.dwords || flat.dwords > n))
                        return true;
                }
            }
        }
        for (const auto c : line) {
            if (c == '{') ++depth;
            if (c == '}' && --depth < 0) return false;
        }
        direct = line.back() == ';' || line.back() == '}' || line.back() == '{';
    }
    return false;
}

bool FlatBinding(const Input& b, const Signature& sig, Num high, Flat flat) {
    // Runtime array sentinels such as data[1] are never a size proof.
    constexpr Text label = "& srt_flatbuf [[buffer(";
    const auto at = sig.args.find(label);
    if (at == Text::npos || !Once(sig.args, label)) return false;
    auto p = sig.args.rfind(", ", at);
    auto type = sig.args.substr(p == Text::npos ? 0 : p + 2, at - (p == Text::npos ? 0 : p + 2));
    if (!Consume(type, "const device _")) return false;
    Num id{}, slot{};
    if (!Number(type, id)) return false;
    auto raw = sig.args.substr(at + label.size());
    const auto end = raw.find(")]]");
    if (end == Text::npos || !Number(raw.substr(0, end), slot) || slot >= 31) return false;
    if (!Once(sig.header, "struct _" + std::string(type) + "\n{\n    uint data[1];\n};")) return false;
    const Binding* found = nullptr;
    for (const auto& r : b.bindings) {
        if (r.kind > 2 || r.index > slot || slot - r.index >= r.count) continue;
        if (found || r.kind != 1 || r.index != slot || r.count != 1 || r.flags != 8) return false;
        found = &r;
    }
    if (!found || (!flat.dwords && (flat.set || flat.binding))) return false;
    for (const auto& r : b.bindings)
        if (&r != found && r.kind <= 2 && r.set == found->set && r.binding == found->binding) return false;
    if (flat.dwords && (flat.dwords <= high || flat.set != found->set || flat.binding != found->binding))
        return false;
    return true;
}

bool SafeReads(const Projection& projected, const Input& b, const Signature& sig, Flat flat) {
    Num high = 0;
    bool uses_flat = false;
    for (const auto line : projected.deleted) {
        std::size_t at = 0, reads = 0;
        while ((at = line.find('[', at)) != Text::npos) {
            if (at + 1 < kFlatAccess.size()) return false;
            auto p = at + 1 - kFlatAccess.size();
            Num index{};
            if (!p || Word(line[p - 1]) || line[p - 1] == '.' || !FlatRead(line.substr(p), index))
                return false;
            high = std::max(index, high);
            uses_flat = true;
            ++reads;
            ++at;
        }
        for (Text token : {"srt_flatbuf", "data"}) {
            std::size_t count = 0;
            for (auto i = line.find(token); i != Text::npos; i = line.find(token, i + token.size()))
                ++count;
            if (reads != count) return false;
        }
        for (auto i = line.find_first_of("*&"); i != Text::npos; i = line.find_first_of("*&", i + 1)) {
            if (!i || i + 1 >= line.size() || line[i - 1] != ' ' || line[i + 1] != ' ') return false;
            auto before = Trim(line.substr(0, i));
            if (before.empty() || (!Word(before.back()) && before.back() != ')' && before.back() != ']'))
                return false;
        }
        if (line.find('%') != Text::npos || line.find(">>") != Text::npos) return false;
        for (auto i = line.find("<<"); i != Text::npos; i = line.find("<<", i + 2)) {
            if (i < 2 || line[i - 1] != ' ' || line[i - 2] != 'u' || !ShiftInRange(Trim(line.substr(i + 2))))
                return false;
        }
        for (auto i = line.find('/'); i != Text::npos; i = line.find('/', i + 1)) {
            auto operand = Trim(line.substr(i + 1));
            if (!Trim(line).starts_with("float _") || !Consume(operand, "in.fs_in_attr") ||
                !operand.ends_with(".x;"))
                return false;
            Num attr{};
            if (!Number(operand.substr(0, operand.size() - 3), attr) ||
                std::ranges::find(projected.attrs, attr) == projected.attrs.end())
                return false;
        }
    }
    return !uses_flat || (FlatBinding(b, sig, high, flat) && BoundEstablished(projected.prefix, high, flat));
}

enum class Status {
    ok,
    abi,
    text,
    projection,
    syntax,
    outputs,
    reads,
    varying,
    dual_names,
    single_names,
    different
};
Status Check(const Input& a, const Input& b, Text vertex, Flat flat = {}) {
    if (a.outputs != 1 || b.outputs != 3 || !Allowed(a) || !Allowed(b) || !SameAbi(a, b)) return Status::abi;
    if (!ValidText(a.source) || !ValidText(b.source)) return Status::text;
    const auto projected = Reduce(b.source);
    if (!projected) return Status::projection;
    auto sig = Parse(b.source, true);
    if (!sig || !Parse(a.source, false)) return Status::syntax;
    if (!OutputOnly(sig->body)) return Status::outputs;
    if (!SafeReads(*projected, b, *sig, flat)) return Status::reads;
    for (auto attr : projected->attrs)
        if (!VisibleVarying(*sig, *projected, attr, vertex)) return Status::varying;
    const auto left = Normalize(projected->stripped, &projected->removed);
    if (left.empty()) return Status::dual_names;
    const auto right = Normalize(a.source, nullptr);
    if (right.empty()) return Status::single_names;
    return left == right ? Status::ok : Status::different;
}

std::vector<Binding> Bindings(const MetalTessellationMslStage& stage) {
    std::vector<Binding> bindings;
    bindings.reserve(stage.resources.size());
    for (const auto& r : stage.resources) {
        bindings.push_back(
            {static_cast<std::uint32_t>(r.kind), r.descriptor_set, r.descriptor_binding, r.metal_index,
             r.sampler_index.value_or(0), r.count,
             static_cast<std::uint8_t>((r.sampler_index ? 1 : 0) | (r.shadgt_aux_data ? 2 : 0) |
                                       (r.writable ? 4 : 0) | (r.runtime_array_at_zero ? 8 : 0))});
    }
    return bindings;
}
} // namespace

bool Direct(const Input& single, const Input& dual, std::string_view single_vertex, Flat flat) noexcept try {
    return Check(single, dual, single_vertex, flat) == Status::ok;
} catch (...) {
    return false;
}

bool Direct(const MetalTessellationMslStage& a, std::uint32_t ma, bool blend_a,
            const MetalTessellationMslStage& b, std::uint32_t mb, bool blend_b, std::string_view vertex,
            Flat flat) noexcept try {
    if (blend_a || blend_b || ma != 1 || mb != 3 || a.resources.size() > 512 || b.resources.size() > 512)
        return false;
    auto ra = Bindings(a), rb = Bindings(b);
    return Direct({a.shader.source, a.shader.entry_point, ra, kRaster, ma,
                   static_cast<std::uint8_t>(a.uses_buffer_sizes)},
                  {b.shader.source, b.shader.entry_point, rb, kRaster, mb,
                   static_cast<std::uint8_t>(b.uses_buffer_sizes)},
                  vertex, flat);
} catch (...) {
    return false;
}

bool Direct(const MetalGuestRasterMslPrograms& a, const MetalGuestRasterMslPrograms& b, Flat flat) noexcept {
    return a.fragment && b.fragment && a.vertex.shader.entry_point == "main0" &&
           Direct(*a.fragment, a.fragment_color_outputs, a.fragment_dual_source, *b.fragment,
                  b.fragment_color_outputs, b.fragment_dual_source, a.vertex.shader.source, flat);
}

} // namespace armgt::metal::pair
