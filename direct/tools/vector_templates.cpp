// Development-only generator for the Direct vector expression templates.
// No guest data is used. Arguments to every expression are synthetic values.
#include <armgt/direct/vector.hpp>
#include "../src/vector_order.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace armgt::direct;
using Text = std::string;
using View = std::string_view;
using U = std::uint32_t;

[[noreturn]] void Fail(View reason) {
    std::cerr << "Vector template error: " << reason << '\n';
    std::exit(1);
}
void Require(bool ok, View reason) {
    if (!ok) Fail(reason);
}

// Canonical instruction IDs are the VOP3 opcode numbers. Lane forms and
// literal placeholders are synthesized through their compact encodings.
std::optional<Instruction> Sample(U op, U absolute = 0, U negate = 0,
                                  U scale = 0, bool clamp = false) {
    std::array<U, 2> words{};
    if (absolute || negate || scale || clamp || (op >= 320 && op < 384)) {
        words = {0xd0000000u | op << 17 | U(clamp) << 11 | absolute << 8 | 6u,
                 negate << 29 | scale << 27 | 259u << 18 | 258u << 9 | 257u};
    } else if (op < 256) {
        words[0] = 0x7c000000u | op << 17 | 2u << 9 | 257u;
    } else if (op < 320) {
        if (op >= 306) return {};
        words[0] = (op - 256u) << 25 | 6u << 17 | 2u << 9 | 257u;
    } else {
        words[0] = 0x7e000000u | 6u << 17 | (op - 384u) << 9 | 257u;
    }
    return Decode(words, 0);
}

struct Expression {
    Text result, body;
};
std::map<Text, Expression> Expressions() {
    const std::array<Text, 3> args{"a", "b", "c"};
    std::map<Text, Expression> output;
    for (U op = 0; op <= 454; ++op) {
        const auto ins = Sample(op);
        if (!ins) continue;
        const auto decoded = DecodeVector(*ins);
        if (!decoded || decoded->form != VectorForm::Normal) continue;
        const auto e = EmitVector(*ins, args, "m");
        Require(e.value.empty() == (decoded->dst == 0xffff), "missing value");
        Require(e.mask.empty() == (decoded->mask_dst == 0xffff), "missing mask");
        if (!e.value.empty()) output["v" + std::to_string(op)] = {"uint", e.value};
        if (!e.mask.empty()) output["m" + std::to_string(op)] = {"bool", e.mask};
    }
    // Exercise each encoded order shortcut with symbolic source values.
    auto order = [&](U op, U a, U c) {
        const auto ins = Decode(std::array{0xd0000006u | op << 17, c << 18 | 258u << 9 | a}, 0);
        Require(bool(ins), "order encoding");
        const auto decoded = DecodeVector(*ins);
        Require(bool(decoded), "order source");
        const auto kind = detail::OrderFor(*ins, *decoded);
        const auto e = EmitVector(*ins, args, "m");
        const auto key = "z" + std::to_string(U(kind));
        Require(kind != detail::OrderForm::General && !e.value.empty() &&
                output.emplace(key, Expression{"uint", e.value}).second, "order form");
    };
    order(271,242,0);
    order(272,242,0);
    order(272,128,0);
    order(343,257,128);
    order(343,242,128);
    // Input modifiers change the sign bit before any arithmetic.
    for (U mod = 1; mod < 4; ++mod) {
        const auto ins = Sample(385, mod & 1, mod >> 1);
        Require(ins.has_value(), "input modifier");
        auto e = EmitVector(*ins, args, "m");
        Require(!e.value.empty(), "input modifier expression");
        output["i" + std::to_string(mod)] = {"uint", std::move(e.value)};
    }
    // Derive the final output scale and clamp from MUL, removing only
    // its multiplication so the modification acts directly on operand a.
    for (U mod = 1; mod < 8; ++mod) {
        const auto ins = Sample(264, 0, 0, mod & 3, (mod & 4) != 0);
        Require(ins.has_value(), "output modifier");
        auto e = EmitVector(*ins, args, "m");
        const Text needle = "*dvF(b)";
        auto at = e.value.find(needle);
        Require(at != Text::npos, "unexpected MUL expression");
        e.value.erase(at, needle.size());
        output["o" + std::to_string(mod)] = {"uint", std::move(e.value)};
    }
    return output;
}

void PrintMsl() {
    std::cout << "#include <metal_stdlib>\nusing namespace metal;\n" << VectorHelpers();
    for (const auto& [name, e] : Expressions()) {
        std::cout << "extern \"C\" " << e.result << " dir_" << name
                  << "(uint a,uint b,uint c,bool m){return " << e.body << ";}\n";
    }
}

struct Block {
    Text predicate, yes, no;
};
struct Def {
    Text block, name, rhs;
};
struct Function {
    std::vector<Def> definitions;
    std::map<Text, Block> blocks{{"%4", {}}}; // Four parameters, implicit entry %4.
    Text result;
};

Text Trim(const Text& line) {
    const auto first = line.find_first_not_of(" \r\t");
    return first == Text::npos ? Text{} : line.substr(first, line.find_last_not_of(" \r\t") - first + 1);
}

// Only consume pure, scalar Apple arithmetic on an acyclic control-flow
// graph. A changed instruction pattern or an effectful call is an error.
Function ParseFunction(std::istream& stream) {
    static const std::regex label(R"((\d+):)");
    static const std::regex br(R"(br i1 (%\d+), label (%\d+), label (%\d+))");
    static const std::regex jump(R"(br label (%\d+))");
    static const std::regex ret(R"(ret (i32|i1) (%\d+|true|false))");
    static const std::regex def(R"((%\d+) = (.+))");
    Function fn;
    Text line, block = "%4";
    bool ended = false;
    std::smatch m;
    while (std::getline(stream, line)) {
        line = Trim(line.substr(0, line.find(';')));
        if (line.empty()) continue;
        if (line == "}") {
            Require(ended && !fn.result.empty(), "unterminated expression");
            return fn;
        }
        if (std::regex_match(line, m, label)) {
            block = "%" + m[1].str();
            Require(ended && fn.blocks.try_emplace(block).second, "malformed block");
            ended = false;
        } else if (ended) {
            Fail(line);
        } else if (std::regex_match(line, m, br)) {
            fn.blocks.at(block) = {m[1], m[2], m[3]};
            ended = true;
        } else if (std::regex_match(line, m, jump)) {
            fn.blocks.at(block) = {"", m[1], ""};
            ended = true;
        } else if (std::regex_match(line, m, ret)) {
            Require(fn.result.empty(), "multiple returns");
            fn.result = m[2];
            ended = true;
        } else if (std::regex_match(line, m, def)) {
            fn.definitions.push_back({block, m[1], m[2]});
        } else {
            Fail(line);
        }
    }
    Fail("truncated function");
}

struct Module {
    std::map<Text, Function> functions;
    std::map<Text, Text> declarations;
};

Module ParseModule() {
    static const std::regex function(R"(define (?:zeroext )?i(?:32|1) @dir_(\w+)\(i32 [^,]*%0, i32 [^,]*%1, i32 [^,]*%2, i1 [^,]*%3\) local_unnamed_addr (#\d+) \{)");
    static const std::regex external(R"((declare (?:i32|float) (@air\.[\w.]+)\([a-z0-9, ]*\)) local_unnamed_addr (#\d+))");
    static const std::regex attributes(R"(attributes (#\d+) = \{ (.+) \})");
    Module m;
    std::set<Text> needed, valid;
    std::smatch part;
    Text line;
    while (std::getline(std::cin, line)) {
        if (std::regex_match(line, part, function)) {
            const Text name = part[1];
            needed.insert(part[2]);
            Require(m.functions.emplace(name, ParseFunction(std::cin)).second, "duplicate expression");
        } else if (std::regex_match(line, part, external)) {
            needed.insert(part[3]);
            Require(m.declarations.emplace(part[2], part[1]).second, "duplicate external");
        } else if (std::regex_match(line, part, attributes)) {
            const Text attrs = part[2];
            if (attrs.find("readnone") != Text::npos && attrs.find("nounwind") != Text::npos &&
                attrs.find("willreturn") != Text::npos && attrs.find("convergent") == Text::npos)
                valid.insert(part[1]);
        } else if (line.starts_with("define ") || line.starts_with("declare ")) {
            Fail(line);
        }
    }
    for (auto& id : needed) Require(valid.contains(id), "unsafe function attributes");
    const auto wanted = Expressions();
    Require(wanted.size() == m.functions.size(), "unexpected expression count");
    for (const auto& [name, _] : wanted) Require(m.functions.contains(name), name);
    return m;
}

struct Step {
    Text rhs, declaration;
};
struct Template {
    std::vector<Step> steps;
    Text result;
};

// Flatten expression-local control flow into SSA selects. We never emit
// branches into the containing shader. Undo path-specific promises such
// as 'nsw' before evaluating arithmetic from both sides of a branch.
class Flatten {
public:
    Flatten(const Module& m, const Function& f) : module(m), fn(f) {}

    Template Run() {
        for (const auto& def : fn.definitions) {
            if (def.rhs.starts_with("extractelement ")) {
                static const std::regex extract(R"(extractelement <4 x i32> (%\d+), i64 ([0-3]))");
                std::smatch m;
                Require(std::regex_match(def.rhs, m, extract), def.rhs);
                bindings[def.name] = Component(m[1], m[2]);
            } else if (def.rhs.find("<4 x ") != Text::npos) {
                vectors.emplace(def.name, def);
            } else if (def.rhs.starts_with("phi ")) {
                bindings[def.name] = Phi(def);
            } else {
                bindings[def.name] = Scalar(def);
            }
        }
        result.result = Ref(fn.result);
        return std::move(result);
    }

private:
    const Module& module;
    const Function& fn;
    Template result;
    std::map<Text, Text> bindings{{"%0", "%0"}, {"%1", "%1"}, {"%2", "%2"}, {"%3", "%3"}};
    std::map<Text, Def> vectors;
    std::map<Text, Text> known;

    Text Ref(const Text& value) const {
        if (!value.starts_with("%")) return value;
        auto it = bindings.find(value);
        if (it == bindings.end()) Fail("unbound SSA " + value);
        return it->second;
    }

    Text Assign(Text rhs, Text dep = {}) {
        auto [it, inserted] = known.try_emplace(rhs);
        if (inserted) {
            it->second = "%" + std::to_string(4 + result.steps.size());
            result.steps.push_back({std::move(rhs), std::move(dep)});
        }
        return it->second;
    }

    Text Select(const Text& predicate, const Text& type, const Text& yes, const Text& no) {
        if (yes == no || no.empty()) return yes;
        if (yes.empty()) return no;
        if (type == "i1" && yes == "true" && no == "false") return Ref(predicate);
        if (type == "i1" && yes == "false" && no == "true") return Assign("xor i1 " + Ref(predicate) + ", true");
        return Assign("select i1 " + Ref(predicate) + ", " + type + " " + yes + ", " + type + " " + no);
    }

    // For a phi, evaluate which incoming value a path would have selected.
    // For a conversion, evaluate whether the path executes its source block.
    Text Path(const Text& target, const Text& type,
              const std::map<Text, Text>& incoming = {}) {
        std::map<Text, Text> memo;
        std::set<Text> active;
        auto visit = [&](auto& self, const Text& block) -> Text {
            if (auto it = memo.find(block); it != memo.end()) return it->second;
            Require(active.insert(block).second && fn.blocks.contains(block), "cyclic or unknown block");
            const auto& b = fn.blocks.at(block);
            const auto follow = [&](const Text& successor) -> Text {
                if (successor == target) {
                    if (incoming.empty()) return "true";
                    Require(incoming.contains(block), "phi edge");
                    return incoming.at(block);
                }
                if (successor.empty()) return incoming.empty() ? "false" : "";
                return self(self, successor);
            };
            Text answer = follow(b.yes);
            if (!b.predicate.empty()) {
                const auto alt = follow(b.no);
                answer = Select(b.predicate, type, answer, alt);
            }
            active.erase(block);
            return memo[block] = std::move(answer);
        };
        return visit(visit, "%4");
    }

    Text Phi(const Def& def, const Text& component = {}) {
        static const std::regex pair(R"(\[ ([^,]+), (%\d+) \])");
        auto end = def.rhs.find(" [");
        Require(end != Text::npos, def.rhs);
        Text type = def.rhs.substr(4, end - 4);
        if (!component.empty()) {
            Require(type == "<4 x float>", "unsupported vector phi");
            type = "float";
        }
        Require(type == "float" || type == "i32" || type == "i1", type);
        std::map<Text, Text> incoming;
        for (std::sregex_iterator i(def.rhs.begin(), def.rhs.end(), pair), last; i != last; ++i) {
            const Text value = (*i)[1], source = (*i)[2];
            incoming[source] = component.empty() ? Ref(value) : Component(value, component);
        }
        Require(incoming.size() > 1, def.rhs);
        return Path(def.block, type, incoming);
    }

    // Follow a constant lane through a returned vector, avoiding unused
    // components of an aggregate such as the four cube results.
    Text Component(const Text& v, const Text& lane) {
        Require(vectors.contains(v), v);
        const auto& d = vectors.at(v);
        if (d.rhs.starts_with("phi ")) return Phi(d, lane);
        static const std::regex cast(R"(bitcast <4 x float> (%\d+) to <4 x i32>)");
        static const std::regex insert(R"(insertelement <4 x float> (undef|%\d+), float (%\d+), i64 ([0-3]))");
        std::smatch m;
        if (std::regex_match(d.rhs, m, cast))
            return Assign("bitcast float " + Component(m[1], lane) + " to i32");
        Require(std::regex_match(d.rhs, m, insert), d.rhs);
        return m[3] == lane ? Ref(m[2]) : Component(m[1], lane);
    }

    Text Scalar(const Def& d) {
        static const std::set<Text> allowed{
            "add", "and", "ashr", "bitcast", "fadd", "fcmp", "fdiv", "fmul",
            "fneg", "fpext", "fsub", "icmp", "lshr", "mul", "or", "select",
            "shl", "sub", "trunc", "xor", "zext"};
        Text code = d.rhs;
        Text dep;
        static const std::regex call(R"((?:tail )?(call (?:float|i32) (@air\.[\w.]+)\([^)]+\)) #\d+)");
        std::smatch m;
        if (std::regex_match(code, m, call)) {
            Text fn_name = m[2];
            Require(module.declarations.contains(fn_name), fn_name);
            dep = module.declarations.at(fn_name);
            code = m[1].str();
        } else {
            Require(allowed.contains(code.substr(0, code.find(' '))), code);
        }
        for (const Text word : {" nuw", " nsw", " exact"}) {
            if (auto at = code.find(word + " "); at != Text::npos) code.erase(at, word.size());
        }
        Require(code.find("undef") == Text::npos && code.find("poison") == Text::npos &&
                code.find('!') == Text::npos && code.find('#') == Text::npos, code);
        Text rhs;
        static const std::regex name(R"(%\d+)");
        auto cursor = code.cbegin();
        for (std::sregex_iterator i(code.begin(), code.end(), name), last; i != last; ++i) {
            rhs.append(cursor, (*i)[0].first);
            Text operand = Ref(i->str());
            if (d.block != "%4" && code.find("@air.convert.") != Text::npos) {
                // Convert only a safe zero on the otherwise inactive branch.
                Require(code.find("(float %") != Text::npos, code);
                operand = Assign("select i1 " + Path(d.block, "i1") +
                                 ", float " + operand + ", float 0.000000e+00");
            }
            rhs += operand;
            cursor = (*i)[0].second;
        }
        rhs.append(cursor, code.cend());
        if (!dep.empty()) rhs += " nounwind readnone willreturn";
        return Assign(std::move(rhs), std::move(dep));
    }
};


// Keep only dependencies of the final SSA result, then densely renumber.
struct EncodedStep {
    Text pattern, declaration;
    std::vector<U> args;
};
struct Recipe {
    U start{}, count{}, result{255};
};

struct Tables {
    std::map<Text, U> imports;
    std::vector<EncodedStep> steps;
    std::map<Text, Recipe> entries;
    std::map<Text, Recipe> unique;
    U longest{};

    Recipe Encode(const Template& t) {
        static const std::regex name(R"(%(\d+))");
        std::vector<EncodedStep> pending;
        std::map<U, U> remap;
        auto visit = [&](auto& self, U index) -> U {
            if (index < 4) return index;
            if (auto found = remap.find(index); found != remap.end()) return found->second;
            Require(index - 4 < t.steps.size(), "dependency index");
            const auto& op = t.steps[index - 4];
            EncodedStep dst{{}, op.declaration, {}};
            auto cursor = op.rhs.cbegin();
            for (std::sregex_iterator i(op.rhs.begin(), op.rhs.end(), name), last; i != last; ++i) {
                dst.pattern.append(cursor, (*i)[0].first);
                dst.pattern += "%";
                const auto arg = U(std::stoul((*i)[1]));
                Require(arg < index, "non-dominating operation");
                dst.args.push_back(self(self, arg));
                cursor = (*i)[0].second;
            }
            dst.pattern.append(cursor, op.rhs.cend());
            Require(dst.args.size() <= 3 && dst.pattern.find_first_of("\"\\\r\n") == Text::npos, dst.pattern);
            if (!dst.declaration.empty()) imports.try_emplace(dst.declaration, U(imports.size() + 1));
            pending.push_back(std::move(dst));
            return remap[index] = U(pending.size() + 3);
        };
        Require(t.result.starts_with("%") || t.result == "true" || t.result == "false", "template return");
        const U answer = t.result == "false" ? 253u : t.result == "true" ? 254u :
                             visit(visit, U(std::stoul(t.result.substr(1))));
        Text signature = std::to_string(answer);
        for (const auto& op : pending) {
            signature += "\n" + op.pattern;
            for (const auto i : op.args) signature += "/" + std::to_string(i);
        }
        if (auto it = unique.find(signature); it != unique.end()) return it->second;
        const auto r = Recipe{U(steps.size()), U(pending.size()), answer};
        longest = std::max(longest, r.count);
        steps.insert(steps.end(), pending.begin(), pending.end());
        return unique.emplace(signature, r).first->second;
    }

    void Write() const {
        Require(steps.size() < 65536 && longest < 249 && imports.size() < 255, "template limit");
        std::cout << "// Generated by tools/vector_templates.cpp from synthetic Direct expressions.\n"
                  << "constexpr std::size_t kLargestProgram = " << longest << ";\n"
                  << "constexpr std::string_view kIntrinsics[] = {\n    \"\",\n";
        std::map<U, Text> ordered;
        for (const auto& [name, id] : imports) ordered[id] = name;
        for (const auto& [_, name] : ordered) std::cout << "    \"" << name << "\",\n";
        std::cout << "};\nconstexpr Step kSteps[] = {\n";
        for (const auto& step : steps) {
            std::cout << "    {\"" << step.pattern << "\", {";
            for (std::size_t j = 0; j < step.args.size(); ++j)
                std::cout << (j ? ", " : "") << step.args[j];
            const U import = step.declaration.empty() ? 0u : imports.at(step.declaration);
            std::cout << "}, " << import << "},\n";
        }
        std::cout << "};\nconstexpr auto kPrograms = [] {\n    Programs p{};\n";
        for (const auto& [name, r] : entries) {
            const Text member = name[0] == 'v' ? "value" : name[0] == 'm' ? "mask" :
                                name[0] == 'i' ? "input" : name[0] == 'z' ? "order" : "output";
            std::cout << "    p." << member << "[" << name.substr(1) << "] = {"
                      << r.start << ", " << r.count << ", " << r.result << "};\n";
        }
        std::cout << "    return p;\n}();\n";
        std::cerr << "templates=" << entries.size() << " distinct=" << unique.size()
                  << " steps=" << steps.size() << " max=" << longest << " imports=" << imports.size() << '\n';
    }
};

void PrintTables() {
    const Module mod = ParseModule();
    Tables tables;
    for (const auto& [key, fn] : mod.functions)
        tables.entries.emplace(key, tables.Encode(Flatten(mod, fn).Run()));
    tables.Write();
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && View(argv[1]) == "--msl") PrintMsl();
    else if (argc == 2 && View(argv[1]) == "--tables") PrintTables();
    else Fail("expected --msl or --tables");
}
