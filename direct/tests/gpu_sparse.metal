#include <metal_stdlib>
using namespace metal;

vertex float4 test_vertex(uint i [[vertex_id]]) {
    const float2 v[] = {float2(-1,-1),float2(3,-1),float2(-1,3)};
    return float4(v[i],0,1);
}

fragment float4 reference_depth(constant uint* words [[buffer(0)]],
                                depth2d<float> depth [[texture(0)]],
                                sampler state [[sampler(0)]]) {
    const float2 uv(as_type<float>(words[13]),as_type<float>(words[14]));
    const auto r = depth.sparse_sample_compare(state,uv,as_type<float>(words[12]));
    const float x = r.resident() ? r.value() : 0.5f;
    const float y = r.resident() ? 0.0f : 1.0f;
    return float4(x,y,x,y);
}
