#pragma once
// Helpers for generated lowerings of x86 vector, bit-manipulation, and CRC instructions.
// Each lowering reads and writes the Rellume ThreadState of the guest thread.

#include "aot_pause.hpp"
#include "aot_state.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

union V256 {
    uint8_t u8[32];
    int8_t i8[32];
    uint16_t u16[16];
    int16_t i16[16];
    uint32_t u32[8];
    int32_t i32[8];
    uint64_t u64[4];
    int64_t i64[4];
    float f32[8];
    double f64[4];
};
static_assert(sizeof(V256) == 32);

static inline V256 vex_reg(const ThreadState* s, int r) {
    V256 v;
    std::memcpy(v.u8, &s->xmm[r], 16);
    std::memcpy(v.u8 + 16, &s->ymm_high[r], 16);
    return v;
}

static inline V256 vex_load(Address address, unsigned bytes) {
    V256 v{};
    std::memcpy(v.u8, reinterpret_cast<const void*>(address), bytes);
    return v;
}

// A VEX.128 destination clears bits 255:128.
static inline void vex_set(ThreadState* s, int r, const V256& v, unsigned width) {
    std::memcpy(&s->xmm[r], v.u8, 16);
    if (width == 32) {
        std::memcpy(&s->ymm_high[r], v.u8 + 16, 16);
    } else {
        s->ymm_high[r] = Lane128{};
    }
}

static inline void vex_store(Address address, const V256& v, unsigned bytes) {
    std::memcpy(reinterpret_cast<void*>(address), v.u8, bytes);
}

template <class To, class From>
static inline To vex_saturate(From value) {
    using L = std::numeric_limits<To>;
    if (value < static_cast<From>(L::min())) return L::min();
    if (value > static_cast<From>(L::max())) return L::max();
    return static_cast<To>(value);
}

// ROUNDPS-style immediate: bit 2 selects MXCSR (round to nearest even here),
// otherwise bits 1:0 select nearest even, down, up, or toward zero.
template <class T>
static inline T vex_round(T value, unsigned mode) {
    if (mode & 4) mode = 0;
    switch (mode & 3) {
    case 0: return __builtin_elementwise_roundeven(value);
    case 1: return std::floor(value);
    case 2: return std::ceil(value);
    default: return std::trunc(value);
    }
}

// CVT*2SI and CVT*2DQ: out-of-range and NaN inputs produce the integer indefinite value.
template <class I, class F>
static inline I vex_to_int(F value, bool truncate) {
    F rounded = truncate ? std::trunc(value) : __builtin_elementwise_roundeven(value);
    constexpr F limit = static_cast<F>(std::numeric_limits<I>::max()) + F(1);
    if (!(rounded >= -limit && rounded < limit)) return std::numeric_limits<I>::min();
    return static_cast<I>(rounded);
}

// RCPPS/RSQRTPS treat denormal sources as zero of the same sign.
static inline float vex_flush(float value) {
    return std::fpclassify(value) == FP_SUBNORMAL ? std::copysign(0.0f, value) : value;
}
static inline float vex_rcp(float value) { return 1.0f / vex_flush(value); }
static inline float vex_rsqrt(float value) { return 1.0f / std::sqrt(vex_flush(value)); }

// Rellume stores ZF, SF, PF (as a byte whose odd parity means PF=0), CF, OF, AF, DF.
static inline void vex_flags(ThreadState* s, bool zf, bool sf, bool cf, bool of) {
    auto* f = reinterpret_cast<uint8_t*>(&s->flags);
    f[0] = zf;
    f[1] = sf;
    f[2] = 1;
    f[3] = cf;
    f[4] = of;
    f[5] = 0;
}

[[noreturn]] static inline void armgt_guest_trap(const char* instruction, Address pc) {
    std::fprintf(stderr, "Guest executed %s at %#llx\n", instruction, static_cast<unsigned long long>(pc));
    std::fflush(stderr);
    std::abort();
}

// PCMPxSTRx: compare the strings in a (first operand) and b (second operand) under the
// immediate's format, aggregation, and polarity. la and lb are the valid element counts.
// Returns IntRes2 and sets CF, ZF, SF, OF as the instruction does (AF = PF = 0).
static inline uint32_t vex_string_compare(ThreadState* s, const V256& a, const V256& b, int la, int lb, unsigned imm) {
    const bool words = imm & 1, is_signed = imm & 2;
    const int n = words ? 8 : 16;
    auto element = [&](const V256& v, int i) -> int32_t {
        if (words) return is_signed ? v.i16[i] : v.u16[i];
        return is_signed ? v.i8[i] : v.u8[i];
    };
    la = la < 0 ? 0 : la > n ? n : la;
    lb = lb < 0 ? 0 : lb > n ? n : lb;
    uint32_t result = 0;
    switch ((imm >> 2) & 3) {
    case 0:  // equal any
        for (int j = 0; j < lb; ++j)
            for (int i = 0; i < la; ++i)
                if (element(a, i) == element(b, j)) result |= 1u << j;
        break;
    case 1:  // ranges: a holds (low, high) pairs
        for (int j = 0; j < lb; ++j)
            for (int i = 0; i + 1 < la; i += 2)
                if (element(b, j) >= element(a, i) && element(b, j) <= element(a, i + 1)) result |= 1u << j;
        break;
    case 2:  // equal each
        for (int i = 0; i < n; ++i) {
            bool va = i < la, vb = i < lb;
            if (va && vb ? element(a, i) == element(b, i) : !va && !vb) result |= 1u << i;
        }
        break;
    default:  // equal ordered: a occurs as a substring of b starting at j
        for (int j = 0; j < n; ++j) {
            bool match = true;
            for (int k = 0; k < n - j && match; ++k) {
                if (k >= la) break;            // a exhausted: matches
                if (j + k >= lb) match = false;  // b exhausted first
                else match = element(a, k) == element(b, j + k);
            }
            if (match) result |= 1u << j;
        }
        break;
    }
    const uint32_t all = (1u << n) - 1;
    switch ((imm >> 4) & 3) {
    case 1: result ^= all; break;
    case 3: result ^= (1u << lb) - 1; break;
    default: break;
    }
    vex_flags(s, lb < n, la < n, result != 0, result & 1);
    return result;
}

// Implicit length: elements before the first zero element.
static inline int vex_string_length(const V256& v, bool words) {
    const int n = words ? 8 : 16;
    for (int i = 0; i < n; ++i)
        if (words ? v.u16[i] == 0 : v.u8[i] == 0) return i;
    return n;
}
