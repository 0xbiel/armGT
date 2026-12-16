#include "metal_fragment_direct_fixture.h"

#include <cstdlib>
#include <iostream>

namespace {
using namespace armgt;
using namespace armgt::metal::pair;
using armgt::metal::pair::fixture::Programs;
int tests = 0;
void Require(bool value, const char* name) {
    if (!value) {
        std::cerr << "Failed " << name << '\n';
        std::exit(1);
    }
    ++tests;
}
void Change(std::string& source, std::string_view from, std::string_view to) {
    auto i = source.find(from);
    if (i == std::string::npos) {
        std::cerr << "Invalid fixture edit\n";
        std::exit(2);
    }
    source.replace(i, from.size(), to);
}
} // namespace

int main() {
    auto a = Programs(false), b = Programs(true);
    constexpr Flat extent{0, 0, 16};
    Require(Direct(a, b, extent), "known extent and independent upper load");
    Require(Direct(a, b), "independent upper load");
    Require(!Direct(b, a), "wrong order");
    Require(!Direct(a, a), "missing extra export");
    Require(!Direct(a, b, {1, 0, 16}), "wrong descriptor set");
    Require(!Direct(a, b, {0, 1, 16}), "wrong binding");
    Require(!Direct(a, b, {0, 0, 3}), "extra word out of range");
    Require(!Direct(a, b, {0, 0, 9}), "upper witness out of range");
    Require(!Direct(*a.fragment, 1, false, *b.fragment, 3, false), "absent extra varying source");
    Require(Direct(*a.fragment, 1, false, *b.fragment, 3, false, a.vertex.shader.source, extent),
            "stage overload");
    const auto reject = [&](const char* label, auto edit) {
        auto left = a, right = b;
        edit(left, right);
        Require(!Direct(left, right, extent), label);
    };
    const auto invalid_source = [&](const char* label, std::string_view from, std::string_view to) {
        reject(label, [&](auto&, auto& right) { Change(right.fragment->shader.source, from, to); });
    };
    const auto invalid_both = [&](const char* label, std::string_view from, std::string_view to) {
        reject(label, [&](auto& left, auto& right) {
            for (auto* programs : {&left, &right})
                Change(programs->fragment->shader.source, from, to);
        });
    };
    {
        auto left = a, right = b;
        constexpr auto insertion = "using namespace metal;\n// Implementation of the GLSL findLSB() function\n";
        Change(left.fragment->shader.source, "using namespace metal;", insertion);
        Require(!Direct(left, right, extent), "annotation must match");
        Change(right.fragment->shader.source, "using namespace metal;", insertion);
        Require(Direct(left, right, extent), "global translator annotation");
    }
    invalid_both("annotation suffix", "using namespace metal;",
                 "using namespace metal;\n// Implementation of the GLSL findLSB() function hidden");
    invalid_both("annotation continuation", "using namespace metal;",
                 "using namespace metal;\n// Implementation of the GLSL findLSB() function\\");
    invalid_both("annotation inside body", "main0_out out = {};",
                 "main0_out out = {};\n// Implementation of the GLSL findLSB() function");
    invalid_both("unrecognized comment", "using namespace metal;", "using namespace metal;\n// helper");
    reject("vertex entry", [](auto& s, auto&) { s.vertex.shader.entry_point = "other"; });
    reject("fragment entry", [](auto&, auto& d) { d.fragment->shader.entry_point = "other"; });
    reject("dual-source blend", [](auto&, auto& d) { d.fragment_dual_source = true; });
    reject("unmatched sizes", [](auto& s, auto&) { s.fragment->uses_buffer_sizes = true; });
    reject("unmatched count", [](auto&, auto& d) { d.fragment->resources[0].count++; });
    reject("unmatched descriptor", [](auto&, auto& d) { d.fragment->resources[0].descriptor_binding++; });
    reject("writable", [](auto& s, auto& d) {
        s.fragment->resources[0].writable = d.fragment->resources[0].writable = true;
    });
    reject("runtime array required", [](auto& s, auto& d) {
        s.fragment->resources[0].runtime_array_at_zero = d.fragment->resources[0].runtime_array_at_zero =
            false;
    });
    reject("mismatched binding order", [](auto& s, auto& d) {
        for (auto* p : {&s, &d}) {
            auto r = p->fragment->resources[0];
            r.metal_index = 1;
            r.descriptor_binding = 1;
            p->fragment->resources.push_back(r);
        }
        std::swap(s.fragment->resources[0], s.fragment->resources[1]);
    });
    reject("missing user location", [](auto& s, auto&) { Change(s.vertex.shader.source, "locn1", "locn2"); });
    reject("mismatched user type",
           [](auto& s, auto&) { Change(s.vertex.shader.source, "float4 vs1", "float3 vs1"); });
    reject("missing varying assignment",
           [](auto& s, auto&) { Change(s.vertex.shader.source, "out.vs1 =", "out.vs0 ="); });
    invalid_source("changed output-0 computation", "0.75f", "0.78125f");
    invalid_source("changed early return", "return out;", "discard_fragment();");
    invalid_source("changed discard", "discard_fragment();", "return out;");
    invalid_source("output dependency", "out.frag_color0 = float4(_4050", "out.frag_color0 = float4(_4070");
    invalid_source("repeated x write", "out.frag_color1.y", "out.frag_color1.x");
    invalid_source("wrong output index", "[[color(1)]]", "[[color(2)]]");
    invalid_source("added write", "in.fs_in_attr1.x;", "in.fs_in_attr1.x++;");
    invalid_source("unknown function", "in.fs_in_attr1.x;", "userFunction(in.fs_in_attr1.x);");
    invalid_source("integer divide", "in.fs_in_attr1.x;", "float(123u / uint(in.fs_in_attr1.x));");
    invalid_source("shift", "in.fs_in_attr1.x;", "float(1u << uint(in.fs_in_attr1.x));");
    invalid_source("indirect pointer", "srt_flatbuf.data[3u]", "*(srt_flatbuf.data + 3u)");
    invalid_source("dynamic index", "srt_flatbuf.data[3u]", "srt_flatbuf.data[uint(in.fs_in_attr0.x)]");
    invalid_source("new word beyond witness", "srt_flatbuf.data[3u]", "srt_flatbuf.data[10u]");
    invalid_both("same out-of-range read", "srt_flatbuf.data[9u]", "srt_flatbuf.data[2u]");
    invalid_both("guarded ternary", "as_type<float>(srt_flatbuf.data[9u]);",
                 "in.fs_in_attr0.x > 0.5f ? as_type<float>(srt_flatbuf.data[9u]) : 0.0f;");
    invalid_both("conditional load", "as_type<float>(srt_flatbuf.data[9u]);",
                 "0.5f;\n    if (in.fs_in_attr0.x > 0.5f)\n    {\n"
                 "        float _6200 = as_type<float>(srt_flatbuf.data[9u]);\n    }");
    invalid_both("unevaluated access", "as_type<float>(srt_flatbuf.data[9u]);",
                 "float(sizeof(srt_flatbuf.data[9u]));");
    invalid_both("alias macro", "using namespace metal;", "using namespace metal;\n#define uint int");
    invalid_both("layout escape", "main0_out out = {};", "main0_out out = {};\n    uint k = sizeof(out);");
    invalid_both("slot disagreement", "srt_flatbuf [[buffer(0)]]", "srt_flatbuf [[buffer(1)]]");
    invalid_both("non-SSA declaration", "main0_out out = {};",
                 "main0_out out = {};\n    float _6021 = 0.0f;\n    float _6021 = 1.0f;");
    std::cout << "Direct source controls passed " << tests << " cases\n";
}
