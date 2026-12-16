#include "armgt/metal_tessellation_shader.hpp"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace {

using namespace armgt;
using Path = std::filesystem::path;
constexpr std::array fixtures{
    std::pair{"patch.vert", R"(
#version 450
layout(set = 1, binding = 4, std430) readonly buffer ControlPoints { vec4 positions[]; };
layout(set = 1, binding = 4, std430) readonly buffer ControlPointWords { uint words[]; };
layout(location = 0) out vec4 points[2];
void main() {
    points[0] = vec4(2, 2, 0, 1);
    if (gl_VertexIndex >= 0 && gl_VertexIndex < positions.length() &&
        uint(gl_VertexIndex) * 4u < uint(words.length()) &&
        words[gl_VertexIndex * 4] == floatBitsToUint(positions[gl_VertexIndex].x)) {
        points[0] = positions[gl_VertexIndex];
    }
    points[0].y += (gl_InstanceIndex & 1) == 0 ? -0.45 : 0.45;
    points[1] = vec4(0, gl_VertexIndex < 4 ? 0.5 : 0.25, gl_InstanceIndex >= 3 ? 0.25 : 0, 1);
}
)"},
    std::pair{"patch.tesc", R"(
#version 450
#ifndef OUTPUT_POINTS
#define OUTPUT_POINTS 3
#endif
layout(vertices = OUTPUT_POINTS) out;
layout(location = 0) in vec4 local_points[][2];
layout(location = 0) out vec4 hull_points[][2];
layout(location = 2) patch out vec4 unused_color;
layout(location = 3) patch out vec4 patch_color;
void main() {
    hull_points[gl_InvocationID] = local_points[gl_InvocationID];
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 2;
        gl_TessLevelOuter[1] = 2;
        gl_TessLevelOuter[2] = 2;
        gl_TessLevelInner[0] = 2;
        unused_color = vec4(0, 0, 1, 1);
        patch_color = vec4(0.25, 0, 0, 0);
    }
}
)"},
    std::pair{"patch.tese", R"(
#version 450
#ifdef DOMAIN_BALLOT
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#endif
layout(triangles, fractional_odd_spacing, cw) in;
layout(location = 0) in vec4 hull_points[][2];
layout(location = 3) patch in vec4 patch_color;
layout(location = 0) out vec4 color;
void main() {
    gl_Position = hull_points[0][0] * gl_TessCoord.x +
                  hull_points[1][0] * gl_TessCoord.y + hull_points[2][0] * gl_TessCoord.z;
    color = hull_points[0][1] + patch_color;
#ifdef DOMAIN_BALLOT
    // Exercise the same ballot mask used by the first active lane of a wave.
    // A wrong lane or a missing broadcast changes the pixel readback.
    uint activeLane = subgroupBallotFindLSB(subgroupBallot(true));
    float firstX = subgroupBroadcastFirst(gl_TessCoord.x);
    if (activeLane >= gl_SubgroupSize || firstX < 0.0 || firstX > 1.0)
        color = vec4(0.0, 0.0, 1.0, 1.0);
#endif
}
)"},
    std::pair{"patch.frag", R"(
#version 450
layout(location = 0) in vec4 color;
layout(set = 2, binding = 5) uniform Palette { vec4 scale; };
layout(set = 2, binding = 6, std430) readonly buffer FlatUserData { uint data[]; };
layout(set = 2, binding = 8) uniform texture2D paint;
layout(set = 2, binding = 9) uniform sampler paint_sampler;
layout(set = 2, binding = 10) uniform texture2DArray shadow_map;
layout(set = 2, binding = 11) uniform samplerShadow shadow_compare;
layout(push_constant, std430) uniform AuxData {
    float xoffset;
    float yoffset;
    float xscale;
    float yscale;
    uvec4 buffer_offsets0;
    uvec4 buffer_offsets1;
    uvec2 buffer_offsets2;
    uvec2 valid_buffers;
    uvec2 valid_images;
} aux;
layout(location = 0) out vec4 pixel;
void main() {
    bool check_clear_one = data[20] == 78u;
    float slice_zero = texture(sampler2DArrayShadow(shadow_map, shadow_compare),
                               vec4(0.5, 0.5, 0.0, check_clear_one ? 0.9 : 0.5));
    pixel = aux.xscale == 32.0 && (aux.valid_buffers.x & 24u) == 24u && (data[20] == 77u || check_clear_one) &&
            (aux.valid_images.x & 12u) == 12u &&
            (check_clear_one ? slice_zero < 0.5 : slice_zero > 0.5) &&
            texture(sampler2DArrayShadow(shadow_map, shadow_compare), vec4(0.5, 0.5, 1.0, 0.5)) < 0.5 &&
            texture(sampler2DArrayShadow(shadow_map, shadow_compare),
                    vec4(0.5, 0.5, 3.0, check_clear_one ? 0.9 : 0.5)) > 0.5 ?
        scale * color * texture(sampler2D(paint, paint_sampler), vec2(0.5)) : vec4(1, 0, 1, 1);
}
)"},
    std::pair{"patch_mrt.frag", R"(
#version 450
layout(location = 0) out vec4 hdr;
layout(location = 1) out vec2 motion;
void main() {
    hdr = vec4(0.25, 0.5, 0.75, 1);
    motion = vec2(0.5, 0.75);
}
)"},
    std::pair{"patch_readback.comp", R"(
#version 450
layout(local_size_x = 1) in;
layout(binding = 0, std430) readonly buffer Color { uint color[]; };
layout(binding = 1, std430) readonly buffer Motion { uint motion[]; };
layout(binding = 2, std430) readonly buffer Depth { uint depth[]; };
layout(binding = 3, std430) readonly buffer Stencil { uint stencil[]; };
layout(binding = 4, std430) writeonly buffer Result { uvec4 result; };
void main() {
    result = uvec4(color[0], motion[0], depth[0], stencil[0]);
}
)"},
    std::pair{"depth.vert", R"(
#version 450
void main() {
    vec2 xy = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);
    gl_Position = vec4(xy, 0.8, 1.0);
}
)"},
    std::pair{"mismatch.frag", R"(
#version 450
layout(location = 1) in vec4 color;
layout(location = 0) out vec4 pixel;
void main() { pixel = color; }
)"},
};

std::vector<std::uint32_t> ReadSpirv(const Path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    ARMGT_CHECK(file);
    const auto size = static_cast<std::streamoff>(file.tellg());
    ARMGT_CHECK(size > 0 && size % sizeof(std::uint32_t) == 0 && size <= 8 * 1024 * 1024);
    std::vector<std::uint32_t> words(size / sizeof(std::uint32_t));
    file.seekg(0);
    ARMGT_CHECK(file.read(reinterpret_cast<char*>(words.data()), size));
    return words;
}

MetalTessellationMslPrograms Prepare(const MetalTessellationPrograms& programs) {
    std::string error;
    auto msl = PrepareMetalTessellationPrograms(programs, error);
    if (!msl) {
        std::fprintf(stderr, "%s\n", error.c_str());
    }
    ARMGT_CHECK(msl);
    return std::move(*msl);
}

int EmitCase(char** args, bool check_shadgt_aux) {
    unsigned points = 0;
    const std::string_view point_count = args[2];
    const auto parsed = std::from_chars(point_count.begin(), point_count.end(), points);
    ARMGT_CHECK(parsed.ec == std::errc{} && parsed.ptr == point_count.end());
    const auto vertex = ReadSpirv(args[3]);
    const auto hull = ReadSpirv(args[4]);
    const auto domain = ReadSpirv(args[5]);
    const auto fragment = ReadSpirv(args[6]);
    std::string error;
    const auto prepared = PrepareMetalTessellationPrograms(
        {vertex, hull, domain, fragment, points, MetalIndexFormat::Uint16}, error);
    if (!prepared) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    const auto& result = *prepared;
    const std::array shaders{
        std::pair{"vertex.metal", &result.vertex}, std::pair{"hull.metal", &result.hull},
        std::pair{"domain.metal", &result.domain}, std::pair{"fragment.metal", &result.fragment},
    };
    for (const auto& [name, stage] : shaders) {
        if (check_shadgt_aux && stage->shader.source.find("push_data.") != std::string::npos) {
            ARMGT_CHECK(std::ranges::any_of(stage->resources, [](const auto& resource) {
                return resource.kind == MetalTessellationResourceKind::PushConstants &&
                       resource.shadgt_aux_data;
            }));
        }
        std::ofstream file(Path(args[7]) / name);
        ARMGT_CHECK(file << stage->shader.source);
    }
    std::printf("%s %u %u %u %u %u %u\n",
                result.topology == MetalPatchTopology::Triangle ? "triangle" : "quad",
                result.input_control_points, result.output_control_points,
                result.vertex_control_point_stride, result.hull_control_point_stride,
                result.patch_constant_stride, result.domain_reads_patch_constants ? 1u : 0u);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--write-fixtures") {
        for (const auto& [name, source] : fixtures) {
            std::ofstream file(Path(argv[2]) / name);
            ARMGT_CHECK(file << source);
        }
        return 0;
    }
    if ((argc == 8 || argc == 9) && std::string_view(argv[1]) == "--emit") {
        ARMGT_CHECK(argc == 8 || std::string_view(argv[8]) == "--check-shadgt-aux");
        return EmitCase(argv, argc == 9);
    }
    ARMGT_CHECK(argc == 7);
    const auto vertex = ReadSpirv(argv[1]);
    const auto hull = ReadSpirv(argv[2]);
    const auto domain = ReadSpirv(argv[3]);
    const auto fragment = ReadSpirv(argv[4]);
    const auto mismatch = ReadSpirv(argv[5]);
    const auto passthrough_hull = ReadSpirv(argv[6]);
    MetalTessellationPrograms programs{vertex, hull, domain, fragment, 4, MetalIndexFormat::Uint16};
    const auto msl = Prepare(programs);
    ARMGT_CHECK(msl.topology == MetalPatchTopology::Triangle &&
                msl.partition == MetalPatchPartition::FractionalOdd &&
                msl.winding == MetalPatchWinding::Clockwise);
    ARMGT_CHECK(msl.input_control_points == 4 && msl.output_control_points == 3 &&
                msl.vertex_control_point_stride == 32 && msl.hull_control_point_stride == 32 &&
                msl.patch_constant_stride == 16 && msl.domain_reads_patch_constants);
    ARMGT_CHECK(msl.vertex.shader.source.find("kernel ") != std::string::npos);
    ARMGT_CHECK(msl.vertex.shader.source.find("[[buffer(21)]]") != std::string::npos);
    ARMGT_CHECK(msl.vertex.uses_buffer_sizes && msl.vertex.resources.size() == 2);
    ARMGT_CHECK(msl.vertex.resources[0].descriptor_binding == 4 &&
                msl.vertex.resources[1].descriptor_binding == 4 &&
                msl.vertex.resources[0].metal_index != msl.vertex.resources[1].metal_index);
    ARMGT_CHECK(msl.hull.shader.source.find("MTLTriangleTessellationFactorsHalf") != std::string::npos);
    ARMGT_CHECK(msl.domain.shader.source.find("patch(triangle, 3)") != std::string::npos);
    ARMGT_CHECK(msl.domain.shader.source.find("[[buffer(23)]]") != std::string::npos);
    ARMGT_CHECK(msl.fragment.resources.size() == 7);
    const auto& uniform = msl.fragment.resources.front();
    ARMGT_CHECK(uniform.kind == MetalTessellationResourceKind::UniformBuffer &&
                uniform.descriptor_set == 2 && uniform.descriptor_binding == 5 &&
                uniform.count == 1);
    ARMGT_CHECK(msl.fragment.resources[1].kind == MetalTessellationResourceKind::StorageBuffer &&
                msl.fragment.resources[1].descriptor_binding == 6);
    ARMGT_CHECK(msl.fragment.resources[2].kind == MetalTessellationResourceKind::PushConstants &&
                msl.fragment.resources[2].shadgt_aux_data);
    using Kind = MetalTessellationResourceKind;
    const auto has_binding = [&](Kind kind, std::uint32_t index) {
        return std::ranges::any_of(msl.fragment.resources, [&](const auto& resource) {
            return resource.kind == kind && resource.descriptor_set == 2 &&
                   resource.descriptor_binding == index;
        });
    };
    ARMGT_CHECK(has_binding(Kind::Texture, 8) && has_binding(Kind::Texture, 10) &&
                has_binding(Kind::Sampler, 9) && has_binding(Kind::Sampler, 11));

    std::string error;
    const auto draw = PlanMetalTessellationDraw(msl, 8, 2, 32, 32, 64, 8192, error);
    ARMGT_CHECK(draw && draw->vertex_threads_x == 8 && draw->vertex_threads_y == 2 &&
                draw->vertex_group_width == 32 && draw->hull_threads == 12 &&
                draw->hull_group_width == 48 && draw->patch_count == 4 &&
                draw->tessellation_factor_stride == 8);
    ARMGT_CHECK(draw->vertex_output_bytes == 512 && draw->hull_output_bytes == 384 &&
                draw->patch_constant_bytes == 64 && draw->tessellation_factor_bytes == 32);
    ARMGT_CHECK(!PlanMetalTessellationDraw(msl, 7, 2, 32, 32, 64, 8192, error));
    ARMGT_CHECK(!PlanMetalTessellationDraw(msl, 8, 2, 32, 32, 2, 8192, error));
    ARMGT_CHECK(!PlanMetalTessellationDraw(msl, 8, 2, 32, 32, 64, 511, error));
    ARMGT_CHECK(!PlanMetalTessellationDraw(msl, 0xfffffffcu, 2, 32, 32, 64, 8192, error));

    constexpr std::uint32_t triangle_odd_cw = 0x49;
    MetalGuestPatchGeometry geometry{0u, 8, 2, 4, 3};
    ARMGT_CHECK(MatchesMetalGuestPatchState(msl, triangle_odd_cw, geometry));
    geometry.hull_threads_per_patch = 1;
    ARMGT_CHECK(!MatchesMetalGuestPatchState(msl, triangle_odd_cw, geometry));
    programs.hull = passthrough_hull;
    const auto passthrough = Prepare(programs);
    ARMGT_CHECK(passthrough.output_control_points == 4);
    ARMGT_CHECK(MatchesMetalGuestPatchState(passthrough, triangle_odd_cw, geometry));
    const auto passthrough_draw = PlanMetalTessellationDraw(passthrough, 8, 2, 32, 32, 64, 8192, error);
    ARMGT_CHECK(passthrough_draw && passthrough_draw->hull_threads == 16 &&
                passthrough_draw->hull_output_bytes == 512);
    ARMGT_CHECK(!MatchesMetalGuestPatchState(passthrough, 0x69, geometry));
    geometry.input_control_points = 3;
    ARMGT_CHECK(!MatchesMetalGuestPatchState(passthrough, triangle_odd_cw, geometry));
    programs.hull = hull;

    programs.fragment = mismatch;
    ARMGT_CHECK(!PrepareMetalTessellationPrograms(programs, error));
    ARMGT_CHECK(error.find("incompatible varying interfaces") != std::string::npos);
    programs.fragment = fragment;
    programs.domain = hull;
    ARMGT_CHECK(!PrepareMetalTessellationPrograms(programs, error));
    ARMGT_CHECK(error.find("Domain shader") != std::string::npos);
    std::puts("Verified linked Metal tessellation modes, buffer layouts, and descriptor mapping offline");
}
