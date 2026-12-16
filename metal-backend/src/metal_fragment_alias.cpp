#include "metal_fragment_alias.h"

#include <array>
#include <charconv>
#include <cstdint>
#include <utility>
#include <vector>

namespace armgt::metal {
namespace {
using Text = std::string_view;
constexpr std::size_t MaxBytes = 256 * 1024;
constexpr std::size_t MaxIds = 16384;
constexpr uint16_t Pinned = UINT16_MAX;

bool Digit(char c) { return '0' <= c && c <= '9'; }
bool Word(char c) {
    return Digit(c) || c == '_' || ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z');
}

bool Identifier(Text s) {
    if (s.empty() || Digit(s.front())) return false;
    for (char c : s) if (!Word(c)) return false;
    return true;
}

bool Numbered(Text s) {
    if (s.size() < 2 || s.front() != '_') return false;
    for (char c : s.substr(1)) if (!Digit(c)) return false;
    return true;
}

bool SimpleType(Text s) {
    if (!s.empty() && s.back() >= '2' && s.back() <= '4') s.remove_suffix(1);
    return s == "bool" || s == "int" || s == "uint" || s == "half" || s == "float";
}

bool LValue(Text s) {
    for (;;) {
        const auto dot = s.find('.');
        if (!Identifier(s.substr(0, dot))) return false;
        if (dot == Text::npos) return true;
        s.remove_prefix(dot + 1);
    }
}

// Limit comparisons to one trusted SPIRV-Cross output dialect. Nothing in
// this prefix is rewritten. No other directives or code-generating tokens.
Text Header(Text source) {
    constexpr Text pragma = "#pragma clang diagnostic ignored \"-Wmissing-prototypes\"\n\n";
    constexpr Text includes = "#include <metal_stdlib>\n#include <simd/simd.h>\n\n";
    constexpr Text signature = "\nfragment main0_out main0(";
    auto rest = source;
    if (rest.starts_with(pragma)) rest.remove_prefix(pragma.size());
    if (!rest.starts_with(includes)) return {};
    rest.remove_prefix(includes.size());
    if (!rest.starts_with("using namespace metal;\n")) return {};
    constexpr auto safe = [] {
        std::array<bool, 128> table{};
        for (char c : Text(" \n{}();,[].<>+*/=!|&^?:%~-")) table[c] = true;
        return table;
    }();
    char prev = 0;
    for (unsigned char c : rest) {
        if (c >= safe.size() || (!Word(c) && !safe[c])) return {};
        if ((prev == '/' && (c == '/' || c == '*')) || (prev == '*' && c == '/') ||
            (prev == '_' && c == '_') || (prev == '?' && c == '?') ||
            (prev == '%' && (c == ':' || c == '>')) || (prev == '<' && (c == '%' || c == ':')) ||
            ((prev == ':' || prev == '-') && c == '>')) return {};
        prev = c;
    }
    const auto sig = source.find(signature);
    if (sig == Text::npos || sig >= 8192 || source.find("fragment ") != sig + 1) return {};
    const auto end = source.find('\n', sig + 1);
    if (end == Text::npos || end >= 8192 || source[end - 1] != ')' ||
        !source.substr(end + 1).starts_with("{\n")) return {};
    return source.substr(0, end + 1);
}

// Only numeric names declared on their own line can change. IDs have a
// single declaration in the entire function. Scope serials keep sibling
// blocks distinct. Exact header identifiers are never remapped.
struct Slot { uint16_t ordinal{}, scope{}, depth{}; };
enum class Block { None, Main, If, Else, Loop };
struct Scope { uint16_t serial{}; Block kind{}; };

struct Proof {
    std::vector<Slot> slots = std::vector<Slot>(MaxIds);
    std::array<Scope, 40> scopes{};
    uint16_t serial{}, depth{}, names{};
    Block next = Block::Main;
    bool allow_else{}, output{};
    std::string key;

    bool Tokens(Text line, Text declaration = {}, bool immutable = false) {
        std::array<char, 64> brackets{};
        std::size_t level = 0, start = 0;
        bool assigned = false;
        for (std::size_t i = 0; i < line.size();) {
            const char c = line[i];
            if (!Word(c)) {
                if (c == '(' || c == '[') {
                    if (level == brackets.size()) return false;
                    brackets[level++] = c == '(' ? ')' : ']';
                } else if (c == ')' || c == ']') {
                    if (!level || brackets[--level] != c) return false;
                } else if (c == ',' && !level && depth) return false;
                else if (c == '=' && depth && i && i + 1 < line.size() &&
                         line[i + 1] != '=' && Text("<>=!").find(line[i - 1]) == Text::npos) {
                    if (assigned || level) return false;
                    assigned = true;
                }
                ++i;
                continue;
            }
            const auto first = i++;
            while (i < line.size() && Word(line[i])) ++i;
            const auto name = line.substr(first, i - first);
            if (!Numbered(name)) continue;
            if (name.size() > 2 && name[1] == '0') return false;
            unsigned id{};
            if (std::from_chars(name.data() + 1, name.data() + name.size(), id).ec != std::errc{}
                || id >= MaxIds) return false;
            auto& slot = slots[id];
            if (!depth) {
                slot.ordinal = Pinned;
                continue;
            }
            if (name.data() == declaration.data()) {
                if (slot.ordinal) return false;
                slot = {++names, scopes[depth].serial, depth};
            } else {
                if (slot.ordinal == Pinned) continue;
                if (!slot.ordinal || slot.depth > depth || slot.scope != scopes[slot.depth].serial ||
                    name == declaration || immutable) return false;
                const auto prev = first ? line.find_last_not_of(' ', first - 1) : Text::npos;
                const auto after = line.find_first_not_of(' ', i);
                if (first && prev != Text::npos && (Word(line[prev]) || line[prev] == '.' ||
                    (line[prev] == ':' && prev && line[prev - 1] == ':'))) return false;
                if (after != Text::npos && line[after] == '(') return false;
                if (first >= 2 && (line[first - 1] == '+' || line[first - 1] == '-') &&
                    Text("eEpP").find(line[first - 2]) != Text::npos) return false;
            }
            // '@' cannot occur in accepted text, so this is injective.
            key.append(line.substr(start, first - start));
            key += '@';
            char digits[6];
            key.append(digits, std::to_chars(digits, digits + sizeof digits, slot.ordinal).ptr);
            key += '@';
            start = i;
        }
        key.append(line.substr(start));
        return !level;
    }

    bool Statement(Text line) {
        if (line.empty()) return true;
        if (next != Block::None) {
            if (line != "{" || depth + 1u >= scopes.size() || serial == UINT16_MAX) return false;
            scopes[++depth] = {++serial, next};
            next = Block::None;
            allow_else = false;
            return Tokens(line);
        }
        if (!depth) return false;
        if (line == "}") {
            allow_else = scopes[depth--].kind == Block::If;
            return Tokens(line);
        }
        if (line == "else" && allow_else) next = Block::Else;
        allow_else = false;
        if (line == "for (;;)") next = Block::Loop;
        if (next != Block::None) return Tokens(line);
        if (line == "main0_out out = {};" && !output && depth == 1) {
            output = true;
            return Tokens(line);
        }
        if (line.find_first_of("{}") != Text::npos) return false;
        if (line.size() > 5 && line.starts_with("if (") && line.ends_with(")") && line.find(';') == Text::npos) {
            next = Block::If;
            return Tokens(line);
        }
        if (!line.ends_with(';') || line.find(';') != line.size() - 1) return false;
        if (line == "return out;" || line == "discard_fragment();" ||
            line == "continue;" || line == "break;") return Tokens(line);
        const auto eq = line.find(" = ");
        if (eq != Text::npos && eq + 3 >= line.size() - 1) return false;
        const auto lhs = line.substr(0, eq == Text::npos ? line.size() - 1 : eq);
        const auto space = lhs.find(' ');
        if (space != Text::npos && SimpleType(lhs.substr(0, space))) {
            const auto name = lhs.substr(space + 1);
            if (Numbered(name)) return Tokens(line, name);
            if (name.ends_with("_copy") && Numbered(name.substr(0, name.size() - 5)) &&
                eq == Text::npos) return Tokens(line);
            return false;
        }
        if (lhs.starts_with("constant ") && eq != Text::npos) {
            const auto amp = lhs.find("& ");
            if (amp == Text::npos || !Identifier(lhs.substr(9, amp - 9))) return false;
            const auto alias = lhs.substr(amp + 2);
            return Identifier(alias) && !Numbered(alias) && Tokens(line, {}, true);
        }
        const auto plus = line.find(" += ");
        return (eq != Text::npos ? LValue(lhs) : plus != Text::npos && LValue(line.substr(0, plus)))
            && Tokens(line);
    }
};
} // namespace

std::string NormalizeFragmentLocals(Text source, Text entry) {
    if (entry != "main0" || source.size() > MaxBytes || !source.ends_with('\n')) return {};
    const auto header = Header(source);
    if (header.empty()) return {};
    Proof proof;
    proof.key.reserve(source.size() + source.size() / 8);
    if (!proof.Tokens(header)) return {};
    source.remove_prefix(header.size());
    while (!source.empty()) {
        const auto end = source.find('\n');
        if (end > 4096) return {};
        auto line = source.substr(0, end);
        source.remove_prefix(end + 1);
        while (line.starts_with(' ')) {
            proof.key += ' ';
            line.remove_prefix(1);
        }
        if (!proof.Statement(line)) return {};
        proof.key += '\n';
    }
    if (proof.depth || proof.next != Block::None || !proof.names || !proof.output) return {};
    return std::move(proof.key);
}

bool EquivalentFragmentLocals(Text a, Text b, Text entry) {
    if (a.size() > MaxBytes || b.size() > MaxBytes || a == b) return false;
    const auto key = NormalizeFragmentLocals(a, entry);
    return !key.empty() && key == NormalizeFragmentLocals(b, entry);
}
} // namespace armgt::metal
