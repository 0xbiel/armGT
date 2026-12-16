#pragma once

namespace armgt::metal {

// A native RG11B10Float write can truncate. Round the 5-bit
// exponent formats to nearest even first, including the
// fixed step below the smallest positive normal (2^-14).
inline constexpr const char* kPackedFilterWrite = R"MSL(
inline float csUnsignedFloat(float x, uint mantissa) {
    if (isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    if (x < 0x1p-14f) {
        float scale = mantissa == 6 ? 0x1p20f : 0x1p19f;
        return rint(x * scale) / scale;
    }
    uint bits = as_type<uint>(x);
    uint shift = 23u - mantissa;
    uint step = 1u << shift;
    uint bias = step / 2u - 1u + ((bits >> shift) & 1u);
    uint rounded = (bits + bias) & ~(step - 1u);
    return as_type<float>(rounded >= 0x47800000u ? 0x7f800000u : rounded);
}
inline float4 csFilteredPixel(float4 v) {
    return float4(csUnsignedFloat(v.r, 6), csUnsignedFloat(v.g, 6), csUnsignedFloat(v.b, 5), 1.0f);
}
)MSL";

} // namespace armgt::metal
