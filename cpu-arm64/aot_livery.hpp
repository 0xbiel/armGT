#pragma once
#include "aot_state.hpp"
#include <cstring>
#include <span>

namespace armgt::aot::livery {
// Return from the axis fit in the 1.71 block encoder. Match the entire loop
// before replacing its dispatch entry; other revisions use their normal AOT code.
constexpr Address entry = 0xa56386, last = 0xa563bc, end = 0xa5641a;
inline uint64_t fingerprint(std::span<const unsigned char> text) {
    uint64_t hash = 14695981039346656037ull;
    for (auto byte : text) hash = (hash ^ byte) * 1099511628211ull;
    return hash;
}
inline bool matches(std::span<const unsigned char> text) {
    return text.size() == end - entry && fingerprint(text) == 0x853c878a09657c4full;
}

template<class T> inline T load(Address address) {
    T value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
    return value;
}

// The first fit pass computes channel extrema, the mean and four covariance
// rows. Only specialize disjoint, normalized color blocks; the single-color
// branch and unusual inputs keep the original implementation.
constexpr Address fit = 0xa561a0, fitLast = 0xa56316, guardSlot = 0x556ece0;
constexpr Address scales = 0x3f41560;
inline bool matchesFit(std::span<const unsigned char> text, Address constants) {
    if (text.size() != entry - fit || fingerprint(text) != 0xf5e8da6d754368daull) return false;
    for (unsigned i = 0; i < 16; ++i) {
        if (load<float>(constants + i * 4) != (i < 8 ? 255.f : 0.5f)) return false;
    }
    return true;
}
template<class T> inline void store(Address address, T value) {
    std::memcpy(reinterpret_cast<void*>(address), &value, sizeof(value));
}
inline bool covariance(ThreadState& s, Address guard) {
#pragma clang fp contract(off)
    const auto count = uint32_t(s.gpr[DX]);
    if (count < 2 || count > 16) return false;
    const auto pixels = s.gpr[SI], block = s.gpr[DI], rows = s.gpr[CX], sp = s.gpr[SP];
    const auto overlaps = [](Address a, size_t n, Address b, size_t m) {
        return a < b ? b - a < n : a - b < m;
    };
    if (overlaps(block, 80, rows, 64) || overlaps(pixels, count*16, block, 80) ||
        overlaps(pixels, count*16, rows, 64) || overlaps(sp-48, 48, pixels, count*16) ||
        overlaps(sp-48, 48, block, 80) || overlaps(sp-48, 48, rows, 64)) return false;
    auto sum = load<float32x4_t>(pixels), lo = sum, hi = sum;
    for (unsigned i = 1; i < count; ++i) {
        const auto v = load<float32x4_t>(pixels + i*16);
        lo = vbslq_f32(vcltq_f32(lo, v), lo, v);
        hi = vbslq_f32(vcgtq_f32(hi, v), hi, v);
        sum = vaddq_f32(sum, v);
    }
    if (!(vminvq_f32(lo) >= 0 && vmaxvq_f32(hi) <= 1 && vmaxvq_f32(sum) <= 16)) return false;
    const auto quantize = [](float32x4_t v) {
#pragma clang fp contract(off)
        return vqmovn_u32(vcvtq_u32_f32(vaddq_f32(vmulq_n_f32(v, 255), vdupq_n_f32(0.5f))));
    };
    const auto packed = vqmovn_u16(vcombine_u16(quantize(lo), quantize(hi)));
    const auto bounds = vreinterpret_u32_u8(packed);
    if (vget_lane_u32(bounds, 0) == vget_lane_u32(bounds, 1)) return false;
    const auto mean = vdivq_f32(sum, vdupq_n_f32(float(count)));
    float32x4_t acc[4]{};
    for (unsigned i = 0; i + 1 < count; ++i) {
        const auto v = vsubq_f32(load<float32x4_t>(pixels + i*16), mean);
        for (int j = 0; j < 4; ++j) acc[j] = vaddq_f32(acc[j], vmulq_n_f32(v, v[j]));
    }
    // Materialize the guest frame exactly, including the original stack guard.
    store(sp-8, s.gpr[5]);
    store(sp-16, s.gpr[14]);
    store(sp-24, s.gpr[3]);
    store(sp-32, load<Address>(guard));
    store(sp-40, packed);
    store(block, pixels);
    store(block+8, count);
    store(block+32, mean);
    store(block+48, lo);
    store(block+64, hi);
    s.gpr[5] = sp-8;
    s.gpr[SP] = sp-40;
    s.gpr[3] = block;
    s.gpr[14] = guard;
    s.gpr[DI] = 0;
    s.gpr[AX] = 16*(count-1);
    s.gpr[DX] = count;
    for (int j = 0; j < 4; ++j) {
        s.xmm[3-j] = vreinterpretq_u32_f32(acc[j]);
        s.ymm_high[j] = vdupq_n_u32(0);
    }
    s.pc += fitLast - fit;
    return true;
}

// The horizontal adds are (x+z)+(y+w), not a sequential reduction. Keep
// each multiply rounded separately and accumulate errors in pixel order.
inline float dot(float32x4_t a, float32x4_t b) {
    const auto products = vmulq_f32(a, b);
    const auto pairs = vadd_f32(vget_low_f32(products), vget_high_f32(products));
    return vget_lane_f32(vpadd_f32(pairs, pairs), 0);
}
inline bool project(ThreadState& s) {
#pragma clang fp contract(off)
    const auto block = s.gpr[3];
    const auto count = load<uint32_t>(block + 8);
    if (count < 2 || count > 16) return false;
    const auto pixels = load<Address>(block);
    const auto mean = load<float32x4_t>(block + 32);
    const auto axis = load<float32x4_t>(block + 16);
    float error = 0;
    for (unsigned i = 0; i < count - 1; ++i) {
        const auto delta = vsubq_f32(load<float32x4_t>(pixels + i * 16), mean);
        const auto residual = vsubq_f32(vmulq_n_f32(axis, dot(delta, axis)), delta);
        error += dot(residual, residual);
    }
    // Let the original last iteration set all scratch registers, comparison
    // flags and stack state, including the guest's stack guard check.
    s.gpr[AX] = count;
    s.gpr[CX] = pixels;
    s.gpr[DX] = count;
    s.gpr[SI] = (count - 1) * 16;
    s.xmm[0] = vreinterpretq_u32_f32(vsetq_lane_f32(error, vdupq_n_f32(0), 0));
    s.xmm[1] = vreinterpretq_u32_f32(mean);
    s.xmm[2] = vreinterpretq_u32_f32(axis);
    s.ymm_high[0] = s.ymm_high[1] = s.ymm_high[2] = vdupq_n_u32(0);
    s.pc += last - entry;
    return true;
}
} // namespace armgt::aot::livery
