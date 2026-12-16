#include <metal_stdlib>
using namespace metal;

struct PrepParams {
    uint dst_width;
    uint dst_height;
};

// Copies and normalizes any guest scanout texture into a private BGRA8Unorm texture
// at the exact MetalFX input dimensions (linear filtering when scaling).
kernel void armgt_metalfx_prep_input(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant PrepParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.dst_width || gid.y >= params.dst_height) {
        return;
    }
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    const float2 uv = (float2(gid) + 0.5f) / float2(params.dst_width, params.dst_height);
    const float4 c = srcTex.sample(s, uv);
    dstTex.write(float4(clamp(c.rgb, 0.0f, 1.0f), 1.0f), gid);
}

// Extracts Rec.709 perceptual luma from RGBA/BGRA color directly at optical-flow resolution.
kernel void armgt_metalfx_luma(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> lumaTex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint w = lumaTex.get_width();
    const uint h = lumaTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    const float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    const float3 rgb = srcTex.sample(s, uv).rgb;
    const float y = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
    lumaTex.write(float4(y, 0.0f, 0.0f, 1.0f), gid);
}

// 2x2 bilinear downsample for coarse optical flow luma pyramid.
kernel void armgt_metalfx_downsample_luma(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint w = dstTex.get_width();
    const uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    const float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    dstTex.write(float4(srcTex.sample(s, uv).r, 0.0f, 0.0f, 1.0f), gid);
}

struct FlowParams {
    uint width;
    uint height;
    int search_radius;
    float prev_scale; // 0.0 for coarse level, 2.0 when refining from half-res flow
    float max_motion_px;
};

// Fast coarse-to-fine pyramidal optical flow (<= 240x135 coarse -> <= 480x270 refine).
// Output motion vector at pixel p in current frame points to (p + mv) in previous frame
// (matching MetalFX motionVectorScale = 1.0 convention).
kernel void armgt_metalfx_optical_flow(
    texture2d<float, access::sample> currLuma [[texture(0)]],
    texture2d<float, access::sample> prevLuma [[texture(1)]],
    texture2d<float, access::sample> coarseFlow [[texture(2)]],
    texture2d<float, access::write> outFlow [[texture(3)]],
    constant FlowParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    const float2 invSize = 1.0f / float2(params.width, params.height);
    const float2 center = float2(gid) + 0.5f;

    float2 baseMv = float2(0.0f);
    if (params.prev_scale > 0.0f) {
        baseMv = coarseFlow.sample(s, center * invSize).xy * params.prev_scale;
    }

    const float2 offs[5] = {
        float2(0.0f, 0.0f),
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2(-1.0f,  1.0f),
        float2( 1.0f,  1.0f),
    };
    float currPatch[5];
    float currMean = 0.0f;
    for (int k = 0; k < 5; ++k) {
        currPatch[k] = currLuma.sample(s, (center + offs[k]) * invSize).r;
        currMean += currPatch[k];
    }
    currMean *= 0.2f;
    float currVar = 0.0f;
    for (int k = 0; k < 5; ++k) {
        currVar += fabs(currPatch[k] - currMean);
    }

    if (currVar < 0.008f) {
        outFlow.write(float4(baseMv * 0.5f, 0.0f, 1.0f), gid);
        return;
    }

    float bestCost = 1e9f;
    float2 bestDelta = float2(0.0f);
    float zeroCost = 0.0f;
    for (int k = 0; k < 5; ++k) {
        const float p = prevLuma.sample(s, (center + offs[k]) * invSize).r;
        zeroCost += fabs(currPatch[k] - p);
    }

    const int r = params.search_radius;
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            const float2 cand = baseMv + float2(float(dx), float(dy));
            float sad = 0.0f;
            for (int k = 0; k < 5; ++k) {
                const float p = prevLuma.sample(s, (center + cand + offs[k]) * invSize).r;
                sad += fabs(currPatch[k] - p);
            }
            const float cost = sad + 0.0015f * length(cand);
            if (cost < bestCost) {
                bestCost = cost;
                bestDelta = float2(float(dx), float(dy));
            }
        }
    }

    float2 mv = baseMv + bestDelta;
    if (zeroCost <= bestCost + 0.012f) {
        mv = float2(0.0f);
    }

    const float mag = length(mv);
    if (mag > params.max_motion_px) {
        mv *= (params.max_motion_px / mag);
    }
    outFlow.write(float4(mv, 0.0f, 1.0f), gid);
}

// Bilateral spatial smoothing of motion vectors + upsample to MetalFX motion resolution + reactive mask + neutral depth.
kernel void armgt_metalfx_finalize_motion(
    texture2d<float, access::sample> flowTex [[texture(0)]],
    texture2d<float, access::sample> currLuma [[texture(1)]],
    texture2d<float, access::sample> prevLuma [[texture(2)]],
    texture2d<float, access::write> outMotion [[texture(3)]],
    texture2d<float, access::write> outReactive [[texture(4)]],
    texture2d<float, access::write> outDepth [[texture(5)]],
    device atomic_uint* diffStats [[buffer(0)]],
    constant float2& flowToMotionScale [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint w = outMotion.get_width();
    const uint h = outMotion.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    const float2 invSize = 1.0f / float2(w, h);
    const float2 uv = (float2(gid) + 0.5f) * invSize;
    const float2 fInv = 1.0f / float2(flowTex.get_width(), flowTex.get_height());

    float2 mCenter = flowTex.sample(s, uv).xy;
    float2 mSum = mCenter * 2.0f;
    float wSum = 2.0f;
    const float2 taps[4] = {
        float2(-1.0f, 0.0f), float2(1.0f, 0.0f),
        float2(0.0f, -1.0f), float2(0.0f, 1.0f)
    };
    for (int i = 0; i < 4; ++i) {
        const float2 m = flowTex.sample(s, uv + taps[i] * fInv).xy;
        const float wt = exp(-length(m - mCenter) * 0.25f);
        mSum += m * wt;
        wSum += wt;
    }
    const float2 mv = (mSum / wSum) * flowToMotionScale;

    const float cY = currLuma.sample(s, uv).r;
    const float pY = prevLuma.sample(s, uv + mv * invSize).r;
    const float residual = fabs(cY - pY);
    const float reactive = clamp((residual - 0.04f) * 3.0f, 0.0f, 1.0f);

    outMotion.write(float4(mv, 0.0f, 0.0f), gid);
    outReactive.write(float4(reactive, 0.0f, 0.0f, 0.0f), gid);
    outDepth.write(float4(0.5f, 0.0f, 0.0f, 0.0f), gid);

    if ((gid.x & 15u) == 0u && (gid.y & 15u) == 0u) {
        const float rawDiff = fabs(cY - prevLuma.sample(s, uv).r);
        atomic_fetch_add_explicit(&diffStats[0], uint(rawDiff * 1024.0f), memory_order_relaxed);
        atomic_fetch_add_explicit(&diffStats[1], 1u, memory_order_relaxed);
    }
}
