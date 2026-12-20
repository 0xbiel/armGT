#include "test_check.hpp"
#include "video_core/renderer_vulkan/geometry_vertex_pull.h"

int main() {
    using Shader::IR::Attribute;
    for (unsigned count : {3, 4, 5}) {
        Vulkan::GeometryVertexPullConfig config;
        config.output_layer_enabled = true;
        for (unsigned c = 0; c < 4; ++c) config.outputs.push_back({Attribute::Position0, c});
        for (unsigned p = 0; p < count; ++p)
            for (unsigned c = 0; c < 4; ++c)
                config.outputs.push_back({Attribute(unsigned(Attribute::Param0) + p), c});
        config.outputs.push_back({Attribute::RenderTargetIndex, 0});
        const auto layout = Vulkan::ValidateGeometryVertexPull(config);
        ARMGT_CHECK(layout.parameter_count == count && layout.layer == 4 + 4 * count);
        ARMGT_CHECK(layout.params[count-1][3] == layout.layer - 1);
        ARMGT_CHECK(layout.record_stride == 4 + 40 * (5 + count * 4) + 114);
        ARMGT_CHECK(!Vulkan::EmitGeometryVertexPull(config).empty());
        auto rejects = [&] {
            try { Vulkan::ValidateGeometryVertexPull(config); }
            catch (const std::invalid_argument&) { return true; }
            return false;
        };
        config.output_layer_enabled = false;
        ARMGT_CHECK(rejects());
        config.output_layer_enabled = true;
        config.outputs.back() = config.outputs.front();
        ARMGT_CHECK(rejects());
        config.outputs.pop_back();
        ARMGT_CHECK(rejects());
    }
}
