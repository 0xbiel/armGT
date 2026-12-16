#pragma once

#include "metal_fragment_direct.h"
#include "metal_raster_shader.h"

#include <string>

namespace armgt::metal::pair::fixture {

// Deliberately synthetic source. A 16-word flat buffer covers every load.
inline MetalGuestRasterMslPrograms Programs(bool dual) {
    MetalGuestRasterMslPrograms p{};
    p.vertex.shader.entry_point = "main0";
    p.vertex.shader.source = R"(#include <metal_stdlib>
using namespace metal;
struct main0_out
{
    float4 position [[position]];
    float4 vs0 [[user(locn0)]];
    float4 vs1 [[user(locn1)]];
};

vertex main0_out main0(uint i [[vertex_id]])
{
    main0_out out = {};
    float2 uv = float2(float((i << 1u) & 2u), float(i & 2u));
    out.position = float4(uv * 2.0f - 1.0f, 0.5f, 1.0f);
    out.vs0 = float4(uv.x, uv.y, 0.5f, 1.0f);
    out.vs1 = float4(uv.y, uv.x, 0.25f, 1.0f);
    return out;
}

)";
    p.fragment_color_outputs = dual ? 3 : 1;
    auto& frag = p.fragment.emplace();
    frag.uses_buffer_sizes = false;
    frag.shader.entry_point = "main0";
    frag.resources.push_back(
        {MetalTessellationResourceKind::StorageBuffer, 0, 0, 0, std::nullopt, 1, false, false, true});
    auto& s = frag.shader.source;
    auto id = [&](unsigned n) { return "_" + std::to_string(n + (dual ? 3000 : 0)); };
    s = "#include <metal_stdlib>\nusing namespace metal;\nstruct " + id(2000) + R"(
{
    uint data[1];
};
struct main0_in
{
    float4 fs_in_attr0 [[user(locn0)]];
    float4 fs_in_attr1 [[user(locn1)]];
};
struct main0_out
{
    float4 frag_color0 [[color(0)]];
)";
    if (dual) s += "    float4 frag_color1 [[color(1)]];\n";
    s += "};\n\nfragment main0_out main0(main0_in in [[stage_in]], const device " + id(2000) +
         "& srt_flatbuf [[buffer(0)]])\n{\n    main0_out out = {};\n";
    s += "    float " + id(1) + " = as_type<float>(srt_flatbuf.data[9u]);\n";
    s += R"(    if (in.fs_in_attr0.x < 0.125f)
    {
        out.frag_color0 = float4(0.25f);
        return out;
    }
    if (in.fs_in_attr0.y < 0.25f)
    {
        discard_fragment();
    }
)";
    for (unsigned n = 2; n <= 1050; ++n)
        s += "    float " + id(n) + " = fract(" + id(n - 1) + " * 0.75f + 0.001f);\n";
    s += "    out.frag_color0 = float4(" + id(1050) + ", in.fs_in_attr0.y, 0.125f, 1.0f);\n";
    if (dual) {
        s += "    float " + id(1070) + " = in.fs_in_attr0.x + as_type<float>(srt_flatbuf.data[3u]);\n";
        s += "    float " + id(1071) + " = in.fs_in_attr1.x;\n";
        s += "    float " + id(1072) + " = " + id(1070) + " + " + id(1071) + ";\n";
        s += "    float " + id(1073) + " = " + id(1072) + " > 0.0f ? " + id(1072) + " : 0.0f;\n";
        s += "    float " + id(1074) + " = " + id(1073) + " + " + id(1070) + ";\n";
        s += "    float " + id(1075) + " = " + id(1074) + " - " + id(1071) + ";\n";
        s += "    float " + id(1076) + " = " + id(1075) + " * " + id(1071) + ";\n";
        s += "    out.frag_color1.x = " + id(1075) + ";\n";
        s += "    out.frag_color1.y = " + id(1076) + ";\n";
    }
    s += "    return out;\n}\n\n";
    return p;
}
} // namespace armgt::metal::pair::fixture
