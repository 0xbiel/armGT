#pragma once
#include "aot_state.hpp"
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <span>

// GT7 1.71 filters every audio block through one multichannel biquad. It computes four
// samples at a time from a block form of the recurrence. The translated loop crosses
// about 25 separately compiled instructions for each group, and the mixer thread never
// catches up. This is the same arithmetic in the same order, without the crossings.
namespace armgt::aot::biquad {

constexpr Address entry = 0x2b580d0, end = 0x2b5842d;

inline uint64_t fingerprint(std::span<const unsigned char> text) {
    uint64_t hash = 14695981039346656037ull;
    for (auto byte : text) hash = (hash ^ byte) * 1099511628211ull;
    return hash;
}
inline bool matches(std::span<const unsigned char> text) {
    return text.size() == end - entry && fingerprint(text) == 0x2ff4bede7f60e6e8ull;
}

template <class T> inline T load(Address address) {
    T value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
    return value;
}

template <class T> inline void store(Address address, T value) {
    std::memcpy(reinterpret_cast<void*>(address), &value, sizeof(value));
}

using F = float32x4_t;
struct Weights { F x0, x1, x2, x3, y2, y1, x_2, x_1; };

// Expand the five coefficients to the weights for four outputs at once. Follow the
// original operation order: a different grouping rounds differently.
inline Weights expand(Address filter) {
#pragma clang fp contract(off)
    const auto low = [](F a, F b) { return vcombine_f32(vget_low_f32(a), vget_low_f32(b)); };
    const auto high = [](F a, F b) { return vcombine_f32(vget_high_f32(a), vget_high_f32(b)); };
    const float b0 = load<float>(filter + 0xc), b1 = load<float>(filter + 0x10), b2 = load<float>(filter + 0x14);
    const float c1 = load<float>(filter + 0x18), c2 = load<float>(filter + 0x1c);
    const F zero = vdupq_n_f32(0), m1 = vdupq_n_f32(c1), m2 = vdupq_n_f32(c2);
    const F v4{b1, b2, 0, 0}, v5{b1, b2, c1, c2}, v7{0, 0, 0, b0};
    const F v6 = v7 * m1 + F{0, 0, b0, b1};
    const F v8 = F{b2, 0, c2, 0} + v5 * m1;
    const F v9 = (F{0, b0, b1, b2} + v7 * m2) + m1 * v6;
    const F v10 = (v5 * m2 + zero) + v8 * m1;
    const F v0 = v9 * m1 + (m2 * v6 + F{b0, b1, b2, 0});
    const F v11 = (v8 * m2 + zero) + v10 * m1;
    const F a = vzip1q_f32(zero, v6), b = vzip2q_f32(v7, v6);
    const F c = vzip1q_f32(v9, v0), d = vzip2q_f32(v9, v0);
    const F e = vzip1q_f32(v4, v8), f = vzip1q_f32(v10, v11);
    const F g = vzip2q_f32(v5, v8), h = vzip2q_f32(v10, v11);
    return {low(a, c), F{0, vgetq_lane_f32(v6, 1), vgetq_lane_f32(c, 2), vgetq_lane_f32(c, 3)},
            low(b, d), high(b, d), low(e, f), high(e, f), low(g, h), high(g, h)};
}

// Returns false, with nothing written, for calls the original should handle.
inline bool run(ThreadState& s) {
#pragma clang fp contract(off)
    const auto filter = s.gpr[DI], states = s.gpr[SI], inputs = s.gpr[DX], outputs = s.gpr[CX];
    const auto count = uint32_t(s.gpr[R8]), channels = uint32_t(s.gpr[R9]);
    if (channels) {
        // Bypassed channels read the last two inputs whatever the count.
        if (count < 2 || count > (1u << 20) || channels > 64) return false;
        const auto w = expand(filter);
        for (uint32_t channel = 0; channel < channels; ++channel) {
            const auto state = load<Address>(states + channel * 8);
            const auto in = load<Address>(inputs + channel * 8), out = load<Address>(outputs + channel * 8);
            // The mask names the channels to leave alone while the filter is on.
            const bool enabled = load<uint32_t>(filter + 8) != 0;
            if (!enabled || ((load<uint64_t>(filter) >> channel) & 1)) {
                const auto last = load<float>(in + (count - 1) * 4), previous = load<float>(in + (count - 2) * 4);
                if (in != out) std::memmove(reinterpret_cast<void*>(out), reinterpret_cast<const void*>(in), size_t{count} * 4);
                store(state, F{last, previous, last, previous});
                continue;
            }
            const auto start = load<F>(state);
            F x1 = vdupq_laneq_f32(start, 0), x2 = vdupq_laneq_f32(start, 1);
            F y1 = vdupq_laneq_f32(start, 2), y2 = vdupq_laneq_f32(start, 3);
            for (uint32_t i = 0; i < count / 4; ++i) {
                const auto x = load<F>(in + i * 16);
                F sum = vdupq_laneq_f32(x, 2) * w.x1 + vdupq_laneq_f32(x, 3) * w.x0;
                sum = vdupq_laneq_f32(x, 1) * w.x2 + sum;
                sum = vdupq_laneq_f32(x, 0) * w.x3 + sum;
                sum = x1 * w.y2 + sum;
                sum = x2 * w.y1 + sum;
                sum = y1 * w.x_2 + sum;
                const F y = y2 * w.x_1 + sum;
                store(out + i * 16, y);
                y2 = vdupq_laneq_f32(y, 2);
                y1 = vdupq_laneq_f32(y, 3);
                x2 = vdupq_laneq_f32(x, 2);
                x1 = vdupq_laneq_f32(x, 3);
            }
            store(state, F{vgetq_lane_f32(x1, 0), vgetq_lane_f32(x2, 0), vgetq_lane_f32(y1, 0), vgetq_lane_f32(y2, 0)});
        }
    }
    // The caller only relies on saved registers, which this never touches.
    s.pc = load<Address>(s.gpr[SP]);
    s.gpr[SP] += 8;
    return true;
}

} // namespace armgt::aot::biquad
