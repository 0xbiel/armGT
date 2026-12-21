#include "metal_slim_textures.h"
#include "test_check.hpp"

using armgt::metal::SlimTextures;

int main() {
    const std::string head = "#include <metal_stdlib>\nusing namespace metal;\n";
    const auto rewrite = [&](std::string body) { return SlimTextures::Rewrite(head + body); };

    const auto color = rewrite("fragment float4 main0(texture2d<float> t [[texture(0)]]) { return t.sample(s, p); }\n");
    ARMGT_CHECK(color.has_value());
    ARMGT_CHECK(color->find("template <> struct texture2d<float, access::sample>") != std::string::npos);
    ARMGT_CHECK(color->find("struct depth2d<") == std::string::npos);
    ARMGT_CHECK(color->find("struct texture2d_array<") == std::string::npos);
    // The shader itself has to survive byte for byte, after the declarations.
    ARMGT_CHECK(color->ends_with("fragment float4 main0(texture2d<float> t [[texture(0)]]) { return t.sample(s, p); }\n"));

    const auto shadow = rewrite("fragment float main0(texture2d_array<float> t) { return spvDepthCast(t).sample_compare(s, p, 0, z); }\n");
    ARMGT_CHECK(shadow && shadow->find("struct depth2d_array<float, access::sample>") != std::string::npos);

    const auto written = rewrite("kernel void main0(texture3d<float, access::write> t) { t.write(c, p); }\n");
    ARMGT_CHECK(written && written->find("struct texture3d<float, access::write>") != std::string::npos);
    ARMGT_CHECK(written->find("struct texture3d<float, access::sample>") == std::string::npos);

    // Leave anything that isn't covered to the original declarations.
    ARMGT_CHECK(!rewrite("fragment float4 main0() { return 0; }\n"));
    ARMGT_CHECK(!rewrite("fragment float4 main0(texturecube<float> t) { return t.sample(s, p); }\n"));
    ARMGT_CHECK(!rewrite("fragment float4 main0(texture2d<float> t) { return t.gather(s, p); }\n"));
    ARMGT_CHECK(!rewrite("fragment float4 main0(texture2d<float> t) { return t.sample(s, p, gradient2d(a, b)); }\n"));
    ARMGT_CHECK(!rewrite("fragment float4 main0(texture2d<float> t) { return t.sample(s, p, bias(1.0)); }\n"));
    ARMGT_CHECK(!SlimTextures::Rewrite("fragment float4 main0(metal::texture2d<float> t) { return 0; }\n"));
    return 0;
}
