#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <string_view>

namespace armgt::metal {

// Each Metal texture type declares hundreds of members, mostly for address spaces
// and features a translated shader never uses. Instantiating those types can cost
// the compiler more than the shader itself. Declare the few members our translator
// emits instead. The parameter types and compiler builtins stay the same, and so
// does the generated code. This relies on toolchain internals, so callers must
// compile the original source if the result is rejected.
struct SlimTextures {
    using Text = std::string_view;

    // Returns nothing when there is nothing to declare or the source uses a call
    // that isn't covered here.
    static std::optional<std::string> Rewrite(Text source) {
        static constexpr Text kAnchor = "using namespace metal;\n";
        const auto anchor = source.find(kAnchor);
        if (anchor == Text::npos || source.find(kAnchor, anchor + 1) != Text::npos) return std::nullopt;
        for (const Text call : {".gather", ".calculate_", ".sparse_", ".atomic_", "min_lod_clamp(", "gradient2d(",
                                "gradient3d(", "gradientcube(", "bias(", "#pragma METAL", "array<texture"}) {
            if (source.find(call) != Text::npos) return std::nullopt;
        }
        const bool compares = source.find(".sample_compare(") != Text::npos;
        std::string types;
        for (const auto& family : kFamilies) {
            for (const Text channel : {"float", "int", "uint"}) {
                for (const Text access : {"sample", "write"}) {
                    const bool sampled = access == "sample";
                    std::string name{family.name};
                    name.append("<").append(channel);
                    if (!sampled) name.append(", access::write");
                    name += '>';
                    // spvDepthCast turns a color texture into the matching depth type.
                    const bool depth = sampled && channel == "float" && !family.depth.empty();
                    if (!Uses(source, name)) continue;
                    Declare(types, family, channel, access, false);
                    if (depth && compares) Declare(types, family, channel, access, true);
                }
            }
        }
        if (types.empty()) return std::nullopt;
        std::string out;
        out.reserve(source.size() + types.size() + 512);
        out.append(source.substr(0, anchor));
        // Metal's own samplers may read a sampler's handle. This one is never used by a shader.
        out += "#pragma METAL internals : enable\nnamespace metal {\n"
               "template <> struct _texture1d_sample<float, access::write, __memory_coherence_threadgroup> {\n"
               "static METAL_FUNC __metal_sampler_t get(sampler s) { return s.val; }\n};\n"
               "using _armgt_sampler = _texture1d_sample<float, access::write, __memory_coherence_threadgroup>;\n";
        out += types;
        out += "}\n#pragma METAL internals : disable\n";
        out.append(source.substr(anchor));
        return out;
    }

private:
    struct Family {
        Text name, depth;      // Metal type and its depth counterpart
        Text suffix;           // builtin suffix
        unsigned dimensions;
        bool layered;
    };
    static constexpr std::array kFamilies{
        Family{"texture2d", "depth2d", "2d", 2, false},
        Family{"texture2d_array", "depth2d_array", "2d_array", 2, true},
        Family{"texture3d", "", "3d", 3, false},
    };

    static bool Uses(Text source, Text name) {
        for (auto at = source.find(name); at != Text::npos; at = source.find(name, at + 1)) {
            const char before = at ? source[at - 1] : ' ';
            if (before != '_' && !(before >= 'a' && before <= 'z') && !(before >= 'A' && before <= 'Z')) return true;
        }
        return false;
    }

    static void Declare(std::string& out, const Family& family, Text channel, Text access, bool depth) {
        const std::string name{depth ? family.depth : family.name};
        const auto builtin = [&](Text operation) {
            return "__metal_" + std::string(operation) + (depth ? "_depth_" : "_texture_") + std::string(family.suffix) + "_t";
        };
        const std::string n = std::to_string(family.dimensions);
        const std::string mode = "int(access::" + std::string(access) + ")";
        const std::string coherence = "int(__memory_coherence_threadgroup)";
        const std::string layer = family.layered ? ", uint array" : "";
        const std::string pass_layer = family.layered ? ", array" : "";
        const std::string color = depth ? std::string(channel) : "vec<" + std::string(channel) + ", 4>";
        // The final null flag and zero color select the result type of the builtin.
        const std::string result = ", static_cast<thread bool*>(nullptr)" + (depth ? std::string{} : ", " + color + "()");
        const std::string func = "METAL_FUNC " + color + " ";
        const std::string offset = ", int" + n + " offset = int" + n + "(0)) const thread { return ";

        out += "template <> struct " + name + "<" + std::string(channel) + ", access::" + std::string(access) + "> {\n";
        for (const Text space : {"thread", "constant"}) {
            out += "METAL_FUNC " + name + "(const " + std::string(space) + " " + name + " &) thread = default;\n";
        }
        out += "thread " + name + " &operator=(const thread " + name + " &) thread = default;\n";
        if (access == "sample") {
            const auto sample = [&](Text method, const std::string& compare, const std::string& pass) {
                const auto call = builtin(method) + "(t, _armgt_sampler::get(s), coord" + pass_layer + pass + ", true, offset, ";
                const auto args = "(sampler s, float" + n + " coord" + layer + compare;
                out += func + std::string(method) + args + offset + call + "false, 0.0f, 0.0f, " + mode + result + "); }\n";
                out += func + std::string(method) + args + ", level options" + offset + call +
                       "true, options.lod, 0.0f, " + mode + result + "); }\n";
            };
            if (depth) {
                const auto call = "__metal_sample_compare_depth_" + std::string(family.suffix) + "_t(t, _armgt_sampler::get(s), coord" +
                                  pass_layer + ", compare_value, true, offset, ";
                const auto args = "sample_compare(sampler s, float" + n + " coord" + layer + ", float compare_value";
                out += func + args + offset + call + "false, 0.0f, 0.0f, " + mode + result + "); }\n";
                out += func + args + ", level options" + offset + call + "true, options.lod, 0.0f, " + mode + result + "); }\n";
            } else {
                sample("sample", "", "");
            }
            out += func + "read(uint" + n + " coord" + layer + ", uint lod = 0) const thread { return " + builtin("read") +
                   "(t, __metal_get_read_sampler(), coord" + pass_layer + ", uint" + n + "(0), lod, " + mode + ", " +
                   coherence + result + "); }\n";
        } else {
            out += "METAL_FUNC void write(" + color + " color, uint" + n + " coord" + layer + ", uint lod = 0) const thread { " +
                   builtin("write") + "(t, coord" + pass_layer + ", color, lod, " + mode + ", " + coherence +
                   ", __METAL_TEXTURE_WRITE_ROUNDING_MODE__); }\n";
        }
        const auto query = [&](Text what, bool lod) {
            out += "METAL_FUNC uint get_" + std::string(what) + (lod ? "(uint lod = 0)" : "()") + " const thread { return " +
                   builtin("get_" + std::string(what)) + (lod ? "(t, lod); }\n" : "(t); }\n");
        };
        query("width", true);
        query("height", true);
        if (family.dimensions == 3) query("depth", true);
        if (family.layered) query("array_size", false);
        query("num_mip_levels", false);
        out += "private:\n__metal_" + std::string(depth ? "depth_" : "texture_") + std::string(family.suffix) + "_t t;\n};\n";
    }
};

} // namespace armgt::metal
